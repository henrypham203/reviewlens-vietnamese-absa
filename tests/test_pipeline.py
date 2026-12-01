import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from fastapi.testclient import TestClient
from api import app
from evaluate import evaluate


class PipelineTests(unittest.TestCase):
    def test_fixed_30_denominator(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pred.npz"
            gold = np.zeros((2, 10), dtype=int)
            gold[0, 0] = 3
            np.savez(path, y=gold, logits=np.eye(4)[gold])
            self.assertAlmostEqual(evaluate(path)["joint_macro_f1_30"], 1 / 30)

    def test_api_contract(self):
        client = TestClient(app)
        row = {"review_id": "a", "review": "Pin tốt"}
        with patch("server.infer", return_value=[row]) as infer:
            self.assertEqual(client.post("/api/predict", json={"reviews": [row]}).json(), {"results": [row]})
            infer.assert_called_once_with([row])
            self.assertEqual(client.post("/api/predict", json={"reviews": [row, row]}).status_code, 400)
