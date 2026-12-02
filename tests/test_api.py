import io
import json
import sys
import unittest
from pathlib import Path

from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app  # noqa: E402


class TestCropDiseaseAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["num_classes"], 38)

    def test_predict_current_missing_and_valid_image(self):
        res_empty = self.client.post("/predict/current")
        self.assertEqual(res_empty.status_code, 400)

        img = Image.new("RGB", (128, 128), (34, 139, 34))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        res = self.client.post(
            "/predict/current",
            data={"image": (buf, "leaf.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("current_disease", data)
        self.assertIn("confidence", data)

    def test_predict_future_and_simulate(self):
        res_bad = self.client.post(
            "/predict/future",
            data=json.dumps({"soil_moisture": 150, "temperature": 25, "humidity": 70, "chlorophyll_index": 30}),
            content_type="application/json",
        )
        self.assertEqual(res_bad.status_code, 400)

        res_ok = self.client.post(
            "/predict/future",
            data=json.dumps({"soil_moisture": 65, "temperature": 26, "humidity": 82, "chlorophyll_index": 35}),
            content_type="application/json",
        )
        self.assertEqual(res_ok.status_code, 200)
        risk = res_ok.get_json()["future_risk"]
        self.assertIn(risk, ("Low", "Medium", "High"))

        res_sim = self.client.post(
            "/simulate",
            data=json.dumps({"future_risk": risk}),
            content_type="application/json",
        )
        self.assertEqual(res_sim.status_code, 200)
        self.assertIn("yield_loss", res_sim.get_json())


if __name__ == "__main__":
    unittest.main()
