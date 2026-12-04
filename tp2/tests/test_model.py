"""Tests unitaires du modèle de Machine Learning sauvegardé."""
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent


class TestModelPipeline(unittest.TestCase):
    def setUp(self):
        self.model_path = BASE_DIR / "model" / "pipeline.joblib"
        self.meta_path = BASE_DIR / "model" / "metadata.json"

        self.assertTrue(self.model_path.exists(), "pipeline.joblib doit exister")
        self.assertTrue(self.meta_path.exists(), "metadata.json doit exister")

        self.pipeline = joblib.load(self.model_path)
        self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def test_metadata_structure(self):
        """Vérifie que le fichier de métadonnées contient toutes les clés requises."""
        self.assertIn("best_model", self.metadata)
        self.assertIn("features", self.metadata)
        self.assertIn("validation", self.metadata)
        self.assertIn("test", self.metadata)
        self.assertEqual(len(self.metadata["features"]), 8)

    def test_pipeline_prediction_single(self):
        """Vérifie qu'un échantillon valide produit une prédiction cohérente."""
        sample = pd.DataFrame([{
            "MedInc": 3.87,
            "HouseAge": 28.0,
            "AveRooms": 5.43,
            "AveBedrms": 1.10,
            "Population": 1425.0,
            "AveOccup": 3.07,
            "Latitude": 35.63,
            "Longitude": -119.57,
        }])[self.metadata["features"]]

        pred = self.pipeline.predict(sample)
        self.assertEqual(len(pred), 1)
        # La cible MedHouseVal est typiquement entre 0.1 et 5.0 (en 100k$)
        self.assertGreater(float(pred[0]), 0.0)
        self.assertLess(float(pred[0]), 10.0)

    def test_pipeline_handles_missing_values(self):
        """Vérifie que le SimpleImputer gère bien les valeurs manquantes sans crash."""
        sample_with_nan = pd.DataFrame([{
            "MedInc": 4.0,
            "HouseAge": 20.0,
            "AveRooms": 5.0,
            "AveBedrms": np.nan,  # Valeur manquante
            "Population": 1000.0,
            "AveOccup": 2.5,
            "Latitude": 36.0,
            "Longitude": -120.0,
        }])[self.metadata["features"]]

        pred = self.pipeline.predict(sample_with_nan)
        self.assertEqual(len(pred), 1)
        self.assertFalse(np.isnan(pred[0]))


if __name__ == "__main__":
    unittest.main()
