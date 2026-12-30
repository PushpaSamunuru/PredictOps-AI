"""Deterministic simulated equipment telemetry. No real machine data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = ["temperature_c", "vibration_mm_s", "pressure_bar", "rpm", "load_pct", "operating_hours", "days_since_service"]
TARGET = "failure"
ENGINEERED = ["thermal_load", "vibration_load", "wear_since_service", "pressure_deviation"]

def generate_data(n=5000, seed=42, scenario="nominal"):
    if scenario not in {"nominal", "drift", "concept"}:
        raise ValueError("Unknown scenario")
    rng = np.random.default_rng(seed)
    drift = scenario == "drift"
    load = np.clip(rng.normal(64 + 17 * drift, 14, n), 5, 100)
    hours = np.clip(rng.gamma(2.3, 3000, n), 0, 30000)
    service = np.clip(rng.gamma(2.5, 34, n), 0, 365)
    temp = np.clip(35 + .55 * load + rng.normal(0, 9, n) + 13 * drift, 10, 150)
    vibration = np.clip(rng.lognormal(.91 + .023 * service / 5 + .4 * drift, .42, n), .1, 30)
    pressure = np.clip(rng.normal(6.0 - .01 * (load - 60) - .5 * drift, .65, n), .1, 16)
    rpm = np.clip(700 + 22 * load + rng.normal(0, 210, n), 0, 5000)
    # Hidden stochastic failure mechanism with nonlinear interactions;
    # labels represent simulated outcomes, not empirical industrial reliability.
    logit = (-3.4 + .06 * (temp - 70) + .43 * (vibration - 4)
             + .012 * (service - 75) + .00012 * (hours - 6000)
             + .32 * abs(pressure - 6) + .018 * (load - 65)
             + .9 * ((temp > 88) & (vibration > 5)))
    if scenario == "concept":
        logit = -1.2 + .1 * (pressure - 6) - .06 * (temp - 70) + .25 * (vibration - 4)
    prob = 1 / (1 + np.exp(-logit))
    failure = rng.binomial(1, prob)
    return pd.DataFrame(dict(temperature_c=temp, vibration_mm_s=vibration, pressure_bar=pressure,
                             rpm=rpm, load_pct=load, operating_hours=hours,
                             days_since_service=service, failure=failure))

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Shared deterministic train/serve feature transformations."""
    def fit(self, X, y=None):
        self.n_features_in_ = len(FEATURES)
        return self

    def transform(self, X):
        out = pd.DataFrame(X).loc[:, FEATURES].astype(float).copy()
        out["thermal_load"] = out.temperature_c * out.load_pct / 100
        out["vibration_load"] = out.vibration_mm_s * out.load_pct / 100
        out["wear_since_service"] = out.operating_hours * out.days_since_service / 365
        out["pressure_deviation"] = (out.pressure_bar - 6).abs()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES + ENGINEERED, dtype=object)
