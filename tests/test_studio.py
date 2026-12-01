import json
import unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from api import app
from evaluate import summarize

ROOT = Path(__file__).resolve().parents[1]

class StudioTests(unittest.TestCase):
    def test_dashboard_matches_predictions(self):
        data = json.loads((ROOT/'web/assets/dev.json').read_text(encoding='utf8'))
        reviews = data['reviews']
        with np.load(next((ROOT/'evidence').rglob('dev_predictions.npz'))) as archive:
            self.assertEqual(data['model_sha'], str(archive['model_sha'].item()))
            y, pred = archive['y'], archive['logits'].argmax(-1)
        np.testing.assert_array_equal([r['gold'] for r in reviews], y)
        np.testing.assert_array_equal([r['pred'] for r in reviews], pred)
        self.assertEqual(data['metrics'], summarize(y, pred))

    def test_offline_cpu(self):
        client = TestClient(app)
        row = {'review_id':'a', 'review':'Pin tốt nhưng camera chụp đêm hơi mờ.'}
        response = client.post('/api/predict-cpu',json={'reviews':[row]})
        self.assertEqual(response.status_code,200)
        result = response.json()['results'][0]
        self.assertEqual(result['model'], 'TF-IDF Logistic')
        self.assertEqual(len(result['labels']), 10)
        np.testing.assert_allclose(np.sum(result['probabilities'],axis=1), 1)
        for path in ['/assets/studio.js','/assets/dev.json','/assets/sb-admin.css','/workbench']:
            self.assertEqual(client.get(path).status_code,200)
