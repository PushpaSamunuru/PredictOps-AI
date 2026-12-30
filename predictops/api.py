"""FastAPI serving, outcome feedback, monitoring and portfolio dashboard."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, monotonic
from collections import deque
from typing import Literal
import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from .data import FEATURES, TARGET, generate_data
from .monitor import EventStore, summarize

ROOT = Path(__file__).resolve().parents[1]

class SensorReading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    temperature_c: float = Field(ge=10, le=150, examples=[72])
    vibration_mm_s: float = Field(ge=.1, le=30, examples=[3.4])
    pressure_bar: float = Field(ge=.1, le=16, examples=[6])
    rpm: float = Field(ge=0, le=5000, examples=[2200])
    load_pct: float = Field(ge=5, le=100, examples=[65])
    operating_hours: float = Field(ge=0, le=30000, examples=[6500])
    days_since_service: float = Field(ge=0, le=365, examples=[75])

class Batch(BaseModel):
    readings: list[SensorReading] = Field(min_length=1,max_length=250)

class Feedback(BaseModel):
    prediction_id: str = Field(min_length=1,max_length=100)
    failure: Literal[0,1]

class Simulation(BaseModel):
    scenario: Literal["nominal","drift","concept"] = "drift"
    count: int = Field(default=150,ge=30,le=500)
    seed: int = Field(default=2026,ge=0,le=2**32-1)

def create_app(artifact_dir=None, db_path=None):
    artifacts = Path(artifact_dir or os.getenv("PREDICTOPS_ARTIFACTS", ROOT/"artifacts"))
    report=json.loads((artifacts/"report.json").read_text())
    model_path=artifacts/"model.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=report["model_sha256"]:
        raise RuntimeError("Artifact checksum differs from manifest. Rebuild artifacts.")
    if report["sklearn_version"]!=sklearn.__version__:
        raise RuntimeError("scikit-learn version mismatch; install requirements or retrain.")
    # Only load a model from the trusted local training pipeline.
    model=joblib.load(model_path)
    threshold=report["threshold"]
    model_id=report["model_id"]
    public_demo=os.getenv("PREDICTOPS_PUBLIC_DEMO","0")=="1"
    store=EventStore(db_path or os.getenv("PREDICTOPS_DB",ROOT/"runtime"/"predictions.sqlite3"),
                     max_events=8000 if public_demo else None)
    app=FastAPI(title="PredictOps AI",version="0.1.0",description="Synthetic predictive-maintenance MLOps demonstration. Not validated for operational decisions.")
    app.state.report=report
    if public_demo:
        # Global lightweight demo guard; a real deployment needs authenticated,
        # distributed rate limits and a reverse proxy with request size limits.
        recent_writes=deque()
        @app.middleware("http")
        async def limit_demo_writes(request: Request, call_next):
            if request.method=="POST":
                try:
                    if int(request.headers.get("content-length","0")) > 131072:
                        return JSONResponse({"detail":"Demo request too large."},status_code=413)
                except ValueError:
                    return JSONResponse({"detail":"Invalid content length."},status_code=400)
                now=monotonic()
                while recent_writes and recent_writes[0] <= now-60:
                    recent_writes.popleft()
                if len(recent_writes)>=60:
                    return JSONResponse({"detail":"Shared demo rate limit reached. Try again in a minute."},status_code=429,
                                        headers={"Retry-After":"60"})
                recent_writes.append(now)
            return await call_next(request)

    def predict(readings, source="live", labels=None):
        started=perf_counter()
        probs=model.predict_proba(pd.DataFrame(readings,columns=FEATURES))[:,1]
        latency=(perf_counter()-started)*1000/len(readings)
        ids=store.record(model_id,readings,probs,threshold,latency,source,labels)
        return [{"prediction_id":i,"failure_probability":float(p),"decision":"inspect" if p>=threshold else "normal",
                 "threshold":threshold,"model_id":model_id} for i,p in zip(ids,probs)]

    @app.get("/",include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent/"static"/"index.html")

    @app.get("/health")
    def health():
        return {"status":"ok","model_id":model_id,"model":report["winner"],"data_source":report["data_source"]}

    @app.get("/api/model")
    def get_model():
        return {k:v for k,v in report.items() if k!="reference_profile"}

    @app.post("/api/predict")
    def single(reading: SensorReading):
        return predict([reading.model_dump()])[0]

    @app.post("/api/predict/batch")
    def batch(payload: Batch):
        return {"predictions":predict([r.model_dump() for r in payload.readings])}

    @app.post("/api/feedback")
    def feedback(payload: Feedback):
        if not store.feedback(payload.prediction_id,model_id,payload.failure):
            raise HTTPException(409,"Prediction not found, not eligible, or already labeled.")
        return {"status":"recorded","prediction_id":payload.prediction_id}

    @app.get("/api/monitor")
    def monitor(source: Literal["live","nominal","drift","concept"]="live",window: int=Query(200,ge=30,le=1000)):
        return {"source":source,**summarize(store.recent(model_id,source,window),report,window)}

    @app.post("/api/simulate")
    def simulate(payload: Simulation):
        frame=generate_data(payload.count,payload.seed,payload.scenario)
        predict(frame[FEATURES].to_dict("records"),payload.scenario,frame[TARGET].tolist())
        return {"source":payload.scenario,"generated":payload.count,**summarize(store.recent(model_id,payload.scenario,payload.count),report,payload.count)}

    return app
