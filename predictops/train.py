"""Train, tune, select and log a model. Run: python -m predictops.train."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, average_precision_score
from .data import FEATURES, ENGINEERED, TARGET, FeatureEngineer, generate_data
from .monitor import classification_metrics, reference_profile

ROOT = Path(__file__).resolve().parents[1]

def pipeline(model):
    return Pipeline([("features",FeatureEngineer()),("impute",SimpleImputer(strategy="median")),
                     ("scale",StandardScaler()),("model",model)])

def train(output=ROOT/"artifacts", n=6000, seed=42, trials=8, tracking=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = generate_data(n, seed)
    train_set, rest = train_test_split(df,test_size=.4,random_state=seed,stratify=df[TARGET])
    val_set, test_set = train_test_split(rest,test_size=.5,random_state=seed,stratify=rest[TARGET])
    X,y = train_set[FEATURES],train_set[TARGET]
    vx,vy = val_set[FEATURES],val_set[TARGET]
    tx,ty = test_set[FEATURES],test_set[TARGET]
    cv = StratifiedKFold(4,shuffle=True,random_state=seed)
    candidates = {
      "Logistic regression":(LogisticRegression(max_iter=1000,random_state=seed),{"model__C":[.01,.05,.1,.5,1,5,10,30],"model__class_weight":[None,"balanced"]}),
      "Random forest":(RandomForestClassifier(random_state=seed,n_jobs=1),{"model__n_estimators":[100,150],"model__max_depth":[4,8,12,None],"model__min_samples_leaf":[3,8,15],"model__class_weight":[None,"balanced_subsample"]}),
      "Histogram gradient boosting":(HistGradientBoostingClassifier(random_state=seed),{"model__learning_rate":[.03,.06,.1],"model__max_leaf_nodes":[7,15,31],"model__max_iter":[80,150],"model__l2_regularization":[0,1,3]})
    }
    tracker = None
    if tracking:
        import mlflow
        tracker = mlflow
        uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(output.parent/'mlflow.db').resolve()}")
        tracker.set_tracking_uri(uri)
        tracker.set_experiment("PredictOps AI - predictive maintenance")
    experiments, fitted = [], {}
    baseline = pipeline(DummyClassifier(strategy="prior")).fit(X,y)
    baseline_ap = float(average_precision_score(vy,baseline.predict_proba(vx)[:,1]))
    if tracker:
        with tracker.start_run(run_name="baseline-prior"):
            tracker.log_params({"model":"DummyClassifier", "seed":seed})
            tracker.log_metric("validation_average_precision",baseline_ap)
    for name,(est,search_space) in candidates.items():
        started=perf_counter()
        search=RandomizedSearchCV(pipeline(est),search_space,n_iter=trials,scoring="average_precision",
                                  cv=cv,random_state=seed,n_jobs=1,refit=True,error_score="raise")
        search.fit(X,y)
        p=search.best_estimator_.predict_proba(vx)[:,1]
        trial_rows=[{"params":params,"mean_cv_average_precision":float(score),"std_cv_average_precision":float(std)}
                    for params,score,std in zip(search.cv_results_["params"],search.cv_results_["mean_test_score"],search.cv_results_["std_test_score"],strict=True)]
        rec={"model":name,"cv_average_precision":float(search.best_score_),"validation_average_precision":float(average_precision_score(vy,p)),
             "best_params":search.best_params_,"train_seconds":round(perf_counter()-started,3),"trials":trial_rows}
        if tracker:
            with tracker.start_run(run_name=name) as run:
                tracker.log_params({"model":name,"seed":seed,"folds":4,**search.best_params_})
                tracker.log_metrics({"cv_average_precision":rec["cv_average_precision"],"validation_average_precision":rec["validation_average_precision"],"train_seconds":rec["train_seconds"]})
                tracker.log_dict(trial_rows,"hyperparameter_trials.json")
                rec["mlflow_run_id"]=run.info.run_id
        experiments.append(rec)
        fitted[name]=search.best_estimator_
    winner=max(experiments,key=lambda r:r["cv_average_precision"])
    model=fitted[winner["model"]]
    vp=model.predict_proba(vx)[:,1]
    thresholds=np.linspace(.05,.95,91)
    threshold=float(max(thresholds,key=lambda t:f1_score(vy,vp>=t,zero_division=0)))
    test_p=model.predict_proba(tx)[:,1]
    metrics=classification_metrics(ty,test_p,threshold)
    model_path=output/"model.joblib"
    joblib.dump(model,model_path,compress=3)
    sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
    report={"project_version":"0.1.0","created_at":datetime.now(timezone.utc).isoformat(),
            "model_id":sha[:16],"model_sha256":sha,"sklearn_version":sklearn.__version__,"data_source":"synthetic equipment telemetry",
            "seed":seed,"dataset_rows":n,"train_rows":len(train_set),"validation_rows":len(val_set),"test_rows":len(test_set),
            "train_prevalence":float(y.mean()),"test_prevalence":float(ty.mean()),"features":FEATURES,"engineered_features":ENGINEERED,
            "winner":winner["model"],"selection_metric":"four-fold training CV average precision",
            "threshold":threshold,"threshold_selection":"maximum F1 on validation only","baseline_validation_average_precision":baseline_ap,
            "experiments":experiments,"test_metrics":metrics,"reference_profile":reference_profile(train_set),
            "tracking_enabled":tracking}
    if tracker:
        with tracker.start_run(run_name="champion-held-out-evaluation") as run:
            tracker.log_params({"winner":winner["model"],"seed":seed,"dataset_rows":n,"decision_threshold":threshold,"model_id":report["model_id"]})
            tracker.log_metrics({"test_"+k:v for k,v in metrics.items() if v is not None})
            tracker.log_artifact(str(model_path))
            report["champion_run_id"]=run.info.run_id
            tracker.log_dict(report,"training_report.json")
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--rows",type=int,default=6000)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--trials",type=int,default=8)
    parser.add_argument("--no-mlflow",action="store_true",help="Disable MLflow explicitly (JSON report remains available).")
    args=parser.parse_args()
    result=train(args.output,args.rows,args.seed,args.trials,not args.no_mlflow)
    print(json.dumps({k:result[k] for k in ["winner","model_id","threshold","test_metrics","tracking_enabled"]},indent=2))
