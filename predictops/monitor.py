"""Windowed drift and delayed-label performance monitoring."""
import json
import sqlite3
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from .data import FEATURES

MIN_WINDOW = 30
MIN_LABELS = 30

def classification_metrics(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= threshold
    diverse = len(np.unique(y)) == 2
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y,p)) if diverse else None,
                average_precision=float(average_precision_score(y,p)) if diverse else None)

def reference_profile(frame):
    profile = {}
    for name in FEATURES:
        values = frame[name].to_numpy()
        cuts = np.unique(np.quantile(values, np.linspace(.1, .9, 9)))
        bins = np.r_[-np.inf, cuts, np.inf]
        counts = np.histogram(values, bins=bins)[0]
        profile[name] = {"cuts": cuts.tolist(), "counts": counts.tolist()}
    return profile

def population_stability_index(values, ref):
    bins = np.r_[-np.inf, ref["cuts"], np.inf]
    actual = np.histogram(values, bins=bins)[0].astype(float)
    expected = np.asarray(ref["counts"], dtype=float)
    # Add small pseudocounts to handle empty bins without infinities.
    a = (actual + .5) / (actual.sum() + .5 * len(actual))
    e = (expected + .5) / (expected.sum() + .5 * len(expected))
    return float(np.sum((a - e) * np.log(a / e)))

class EventStore:
    def __init__(self, path, max_events=None):
        self.max_events = max_events
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY, model_id TEXT NOT NULL, created TEXT NOT NULL,
                features TEXT NOT NULL, probability REAL NOT NULL, decision INTEGER NOT NULL,
                latency_ms REAL NOT NULL, label INTEGER, source TEXT NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON predictions(model_id, created)")
    def connect(self):
        return sqlite3.connect(self.path, timeout=10)
    def record(self, model_id, features, probabilities, threshold, latency_ms, source="live", labels=None):
        ids = [str(uuid4()) for _ in probabilities]
        created = datetime.now(timezone.utc).isoformat()
        if labels is None:
            labels = [None] * len(ids)
        with self.connect() as conn:
            conn.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)", [
                (i, model_id, created, json.dumps(f, allow_nan=False), float(p), int(p >= threshold),
                 float(latency_ms), None if y is None else int(y), source)
                for i, f, p, y in zip(ids, features, probabilities, labels, strict=True)])
            if self.max_events is not None:
                conn.execute("DELETE FROM predictions WHERE rowid IN (SELECT rowid FROM predictions ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                             (self.max_events,))
        return ids
    def feedback(self, i, model_id, label):
        with self.connect() as conn:
            count = conn.execute("UPDATE predictions SET label=? WHERE id=? AND model_id=? AND source='live' AND label IS NULL",
                                 (label,i,model_id)).rowcount
            return count == 1
    def recent(self, model_id, source, window):
        with self.connect() as conn:
            conn.row_factory = sqlite3.Row
            return list(conn.execute("SELECT * FROM predictions WHERE model_id=? AND source=? ORDER BY rowid DESC LIMIT ?",
                                (model_id,source,window)))

def summarize(rows, report, window):
    n = len(rows)
    profile = report["reference_profile"]
    drift = []
    if n >= MIN_WINDOW:
        features = [json.loads(row["features"]) for row in rows]
        for name in FEATURES:
            psi = population_stability_index([f[name] for f in features], profile[name])
            drift.append({"feature":name,"psi":psi,"status": "alert" if psi >= .25 else "watch" if psi >= .1 else "stable"})
    labeled = [row for row in rows if row["label"] is not None]
    perf = None
    warnings = []
    if any(x["status"] == "alert" for x in drift):
        warnings.append("Feature drift detected. Review the incoming distribution.")
    if len(labeled) >= MIN_LABELS:
        perf = classification_metrics([r["label"] for r in labeled],[r["probability"] for r in labeled],report["threshold"])
        for metric in ["f1", "average_precision"]:
            if perf[metric] is not None and report["test_metrics"][metric] - perf[metric] >= .10:
                warnings.append(f"{metric} decreased by at least 0.10 from the held-out reference.")
    return {"window":window,"sample_count":n,"labeled_count":len(labeled),"label_coverage":len(labeled)/n if n else None,
            "alert_count":sum(x["status"] == "alert" for x in drift),"drift":drift,"performance":perf,
            "mean_latency_ms":float(np.mean([r["latency_ms"] for r in rows])) if n else None,
            "positive_prediction_rate":float(np.mean([r["decision"] for r in rows])) if n else None,
            "warnings":warnings,"min_samples":MIN_WINDOW,"min_labels":MIN_LABELS}
