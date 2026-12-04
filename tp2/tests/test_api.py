"""Tests d'intégration des endpoints FastAPI et de la persistance en base de données."""
import unittest
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from pydantic import ValidationError
from api.main import (
    app,
    House,
    BatchHouseRequest,
    health,
    get_metrics,
    predict,
    predict_batch,
    history,
    stats,
    clear_history,
)


class TestAPIEndpoints(unittest.TestCase):
    def test_health(self):
        """Vérifie l'endpoint health."""
        res = health()
        self.assertEqual(res["status"], "ok")
        self.assertIn("model", res)
        self.assertIn("features", res)

    def test_metrics(self):
        """Vérifie l'endpoint metrics."""
        res = get_metrics()
        self.assertIn("validation", res)
        self.assertIn("test", res)
        self.assertIn("best_model", res)

    def test_pydantic_validation_success(self):
        """Vérifie qu'un payload valide instancie correctement House."""
        house = House(
            MedInc=4.5,
            HouseAge=25.0,
            AveRooms=5.5,
            AveBedrms=1.1,
            Population=1200.0,
            AveOccup=3.0,
            Latitude=37.88,
            Longitude=-122.23,
        )
        self.assertEqual(house.MedInc, 4.5)

    def test_pydantic_validation_failure(self):
        """Vérifie que les contraintes rejettent les valeurs hors limites."""
        # MedInc <= 0 doit échouer
        with self.assertRaises(ValidationError):
            House(
                MedInc=-2.0,
                HouseAge=25.0,
                AveRooms=5.5,
                AveBedrms=1.1,
                Population=1200.0,
                AveOccup=3.0,
                Latitude=37.88,
                Longitude=-122.23,
            )

        # Latitude en dehors de la Californie doit échouer
        with self.assertRaises(ValidationError):
            House(
                MedInc=4.5,
                HouseAge=25.0,
                AveRooms=5.5,
                AveBedrms=1.1,
                Population=1200.0,
                AveOccup=3.0,
                Latitude=55.0,  # Hors Californie
                Longitude=-122.23,
            )

    def test_predict_and_history(self):
        """Vérifie le flux complet : prédiction, persistance DB et lecture d'historique."""
        house = House(
            MedInc=6.0,
            HouseAge=30.0,
            AveRooms=6.0,
            AveBedrms=1.0,
            Population=800.0,
            AveOccup=2.5,
            Latitude=34.05,
            Longitude=-118.25,
        )
        pred_res = predict(house)
        self.assertIn("estimated_price_usd", pred_res)
        self.assertGreater(pred_res["estimated_price_usd"], 10_000)
        self.assertIn("estimated_price_formatted", pred_res)
        self.assertIn("id", pred_res)

        # Vérification de l'historique
        hist = history(limit=5)
        self.assertIsInstance(hist, list)
        self.assertGreater(len(hist), 0)
        self.assertEqual(hist[0]["id"], pred_res["id"])

        # Vérification des stats
        st = stats()
        self.assertGreater(st["total_estimations"], 0)
        self.assertGreater(st["avg_price"], 0)

    def test_predict_batch(self):
        """Vérifie la prédiction par lot."""
        batch = BatchHouseRequest(
            houses=[
                House(
                    MedInc=3.5,
                    HouseAge=20.0,
                    AveRooms=5.0,
                    AveBedrms=1.0,
                    Population=1000.0,
                    AveOccup=3.0,
                    Latitude=36.0,
                    Longitude=-120.0,
                ),
                House(
                    MedInc=7.0,
                    HouseAge=15.0,
                    AveRooms=6.5,
                    AveBedrms=1.2,
                    Population=1500.0,
                    AveOccup=2.8,
                    Latitude=37.7,
                    Longitude=-122.4,
                ),
            ]
        )
        res = predict_batch(batch)
        self.assertEqual(res["count"], 2)
        self.assertEqual(len(res["predictions"]), 2)
        for p in res["predictions"]:
            self.assertGreater(p["estimated_price_usd"], 0)


if __name__ == "__main__":
    unittest.main()
