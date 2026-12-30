import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from predictops.api import create_app
from predictops.data import FEATURES, ENGINEERED, FeatureEngineer, generate_data
from predictops.monitor import population_stability_index, reference_profile

ROOT=Path(__file__).resolve().parents[1]
EXAMPLE=dict(temperature_c=72,vibration_mm_s=3.4,pressure_bar=6,rpm=2200,
             load_pct=65,operating_hours=6500,days_since_service=75)

class DataTests(unittest.TestCase):
    def test_reproducible(self):
        self.assertTrue(generate_data(100,8).equals(generate_data(100,8)))
    def test_features(self):
        frame=generate_data(100)[FEATURES]
        out=FeatureEngineer().fit_transform(frame)
        self.assertEqual(list(out.columns),FEATURES+ENGINEERED)
        np.testing.assert_allclose(out.thermal_load,frame.temperature_c*frame.load_pct/100)
        self.assertTrue(np.isfinite(out).all().all())
    def test_input_not_mutated(self):
        frame=generate_data(20)[FEATURES]
        old=frame.copy()
        FeatureEngineer().fit_transform(frame)
        self.assertTrue(frame.equals(old))
    def test_psi_reference(self):
        train=generate_data(6000)
        ref=reference_profile(train)
        x=population_stability_index(train.temperature_c,ref["temperature_c"])
        self.assertAlmostEqual(x,0)
    def test_psi_shift(self):
        train=generate_data(6000)
        shifted=generate_data(1000,88,"drift")
        self.assertGreater(population_stability_index(shifted.temperature_c,reference_profile(train)["temperature_c"]),.25)
    def test_training_manifest(self):
        report=json.loads((ROOT/"artifacts"/"report.json").read_text())
        self.assertEqual(report["train_rows"]+report["validation_rows"]+report["test_rows"],report["dataset_rows"])
        self.assertEqual(report["winner"],max(report["experiments"],key=lambda x:x["cv_average_precision"])["model"])
        self.assertLessEqual(report["test_metrics"]["average_precision"],1)
        self.assertGreater(report["test_metrics"]["average_precision"], report["test_prevalence"])
        self.assertTrue(0 < report["threshold"] < 1)

class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.client=TestClient(create_app(db_path=Path(self.tmp.name)/"db.sqlite3"))
    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()
    def predict(self, reading=EXAMPLE):
        res=self.client.post("/api/predict",json=reading)
        self.assertEqual(res.status_code,200,res.text)
        return res.json()
    def simulate(self,scenario,count=500):
        res=self.client.post("/api/simulate",json={"scenario":scenario,"count":count,"seed":2026})
        self.assertEqual(res.status_code,200,res.text)
        return res.json()
    def test_home(self):
        res=self.client.get("/")
        self.assertEqual(res.status_code,200)
        self.assertIn("PredictOps AI",res.text)
    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"],"ok")
    def test_model_manifest(self):
        x=self.client.get("/api/model").json()
        self.assertIn("test_metrics",x)
        self.assertEqual(len(x["experiments"]),3)
        self.assertNotIn("reference_profile",x)
    def test_predict_bounds(self):
        p=self.predict()
        self.assertTrue(0<=p["failure_probability"]<=1)
        self.assertEqual(p["decision"],"inspect" if p["failure_probability"]>=p["threshold"] else "normal")
    def test_high_risk(self):
        low=self.predict()
        high=self.predict(dict(temperature_c=105,vibration_mm_s=10,pressure_bar=4,rpm=3500,
                               load_pct=94,operating_hours=18000,days_since_service=280))
        self.assertGreater(high["failure_probability"],low["failure_probability"])
    def test_reject_invalid(self):
        res=self.client.post("/api/predict",json={**EXAMPLE,"load_pct":101})
        self.assertEqual(res.status_code,422)
    def test_reject_extra(self):
        self.assertEqual(self.client.post("/api/predict",json={**EXAMPLE,"failure":1}).status_code,422)
    def test_reject_missing(self):
        self.assertEqual(self.client.post("/api/predict",json={}).status_code,422)
    def test_batch(self):
        r=self.client.post("/api/predict/batch",json={"readings":[EXAMPLE,EXAMPLE]})
        self.assertEqual(r.status_code,200)
        ps=r.json()["predictions"]
        self.assertEqual(len(ps),2)
        self.assertNotEqual(ps[0]["prediction_id"],ps[1]["prediction_id"])
        self.assertAlmostEqual(ps[0]["failure_probability"],ps[1]["failure_probability"])
    def test_batch_limit(self):
        self.assertEqual(self.client.post("/api/predict/batch",json={"readings":[EXAMPLE]*251}).status_code,422)
    def test_insufficient_monitor(self):
        self.predict()
        m=self.client.get("/api/monitor").json()
        self.assertEqual(m["sample_count"],1)
        self.assertEqual(m["drift"],[])
        self.assertIsNone(m["performance"])
    def test_feedback(self):
        i=self.predict()["prediction_id"]
        self.assertEqual(self.client.post("/api/feedback",json={"prediction_id":i,"failure":1}).status_code,200)
        self.assertEqual(self.client.get("/api/monitor").json()["labeled_count"],1)
    def test_feedback_duplicate(self):
        i=self.predict()["prediction_id"]
        body={"prediction_id":i,"failure":1}
        self.client.post("/api/feedback",json=body)
        self.assertEqual(self.client.post("/api/feedback",json=body).status_code,409)
    def test_feedback_unknown(self):
        self.assertEqual(self.client.post("/api/feedback",json={"prediction_id":"unknown","failure":0}).status_code,409)
    def test_feature_drift(self):
        m=self.simulate("drift")
        self.assertGreater(m["alert_count"],0)
        self.assertEqual(m["labeled_count"],500)
        self.assertIsNotNone(m["performance"])
    def test_nominal(self):
        m=self.simulate("nominal")
        self.assertEqual(m["alert_count"],0)
        self.assertIsNotNone(m["performance"])
    def test_concept_drift(self):
        m=self.simulate("concept")
        self.assertLess(m["performance"]["average_precision"],self.client.get("/api/model").json()["test_metrics"]["average_precision"]-.1)
        self.assertTrue(m["warnings"])
    def test_isolated_monitoring(self):
        self.predict()
        self.simulate("drift",100)
        self.assertEqual(self.client.get("/api/monitor?source=live").json()["sample_count"],1)
        self.assertEqual(self.client.get("/api/monitor?source=drift").json()["sample_count"],100)
    def test_invalid_window(self):
        self.assertEqual(self.client.get("/api/monitor?window=1").status_code,422)

if __name__=="__main__":
    unittest.main()
