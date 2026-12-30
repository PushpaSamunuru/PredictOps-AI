"""Public demo-only guards and bounded monitoring store."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from predictops.api import create_app
from predictops.monitor import EventStore

class PublicDemoTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        with patch.dict("os.environ",{"PREDICTOPS_PUBLIC_DEMO":"1"}):
            self.client=TestClient(create_app(db_path=Path(self.tmp.name)/"demo.db"))
    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()
    def test_request_size_limit(self):
        self.assertEqual(self.client.post("/api/predict",content=b"x"*131073).status_code,413)
    def test_write_rate_limit(self):
        for _ in range(60):
            self.assertEqual(self.client.post("/api/predict",json={}).status_code,422)
        self.assertEqual(self.client.post("/api/predict",json={}).status_code,429)
        self.assertEqual(self.client.get("/health").status_code,200)
    def test_bounded_event_history(self):
        db=EventStore(Path(self.tmp.name)/"retention.db",max_events=2)
        db.record("demo",[{}]*4,[.1,.2,.3,.4],.5,1)
        self.assertEqual(len(db.recent("demo","live",10)),2)
