"""API REST FastAPI pour la prédiction des prix immobiliers (California Housing).
Lancement : uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from api.database import save_prediction, fetch_history, fetch_stats, delete_all_history

# Chemins absolus
BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "model" / "pipeline.joblib"
METADATA_PATH = BASE / "model" / "metadata.json"

# Vérification du modèle
if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError(
        "Modèle ou métadonnées manquants. Veuillez d'abord exécuter : python train.py"
    )

pipeline = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

app = FastAPI(
    title="API d'Estimation Immobilière (California Housing)",
    description=(
        "API REST développée avec FastAPI permettant d'estimer la valeur médiane "
        "d'un bien immobilier en Californie à partir d'un pipeline scikit-learn entraîné."
    ),
    version="2.0.0",
)

# Configuration CORS pour autoriser les requêtes depuis Streamlit, React ou tout client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class House(BaseModel):
    """Schéma de validation des caractéristiques d'un bien immobilier."""
    MedInc: float = Field(
        ...,
        gt=0.0,
        le=20.0,
        description="Revenu médian des ménages dans le quartier (en dizaines de milliers de $ USD, ex: 3.87 = ~38 700 $)",
        example=4.5,
    )
    HouseAge: float = Field(
        ...,
        ge=1.0,
        le=100.0,
        description="Âge médian des logements dans le quartier (en années)",
        example=25.0,
    )
    AveRooms: float = Field(
        ...,
        gt=0.5,
        le=50.0,
        description="Nombre moyen de pièces par logement",
        example=5.4,
    )
    AveBedrms: float = Field(
        ...,
        gt=0.2,
        le=20.0,
        description="Nombre moyen de chambres par logement",
        example=1.05,
    )
    Population: float = Field(
        ...,
        gt=1.0,
        le=50000.0,
        description="Population totale du bloc/quartier",
        example=1200.0,
    )
    AveOccup: float = Field(
        ...,
        gt=0.5,
        le=50.0,
        description="Nombre moyen d'occupants par foyer",
        example=3.0,
    )
    Latitude: float = Field(
        ...,
        ge=32.0,
        le=42.5,
        description="Latitude géographique en Californie (ex: 37.88 pour Berkeley / SF)",
        example=37.88,
    )
    Longitude: float = Field(
        ...,
        ge=-125.0,
        le=-114.0,
        description="Longitude géographique en Californie (ex: -122.23 pour Berkeley / SF)",
        example=-122.23,
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 4.5,
                "HouseAge": 28.0,
                "AveRooms": 5.4,
                "AveBedrms": 1.1,
                "Population": 1400.0,
                "AveOccup": 3.0,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    }


class BatchHouseRequest(BaseModel):
    """Requête de prédiction pour plusieurs logements en une seule passe."""
    houses: List[House]


@app.get("/", include_in_schema=False)
def root():
    """Redirige automatiquement vers la documentation Swagger interactive."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Système"])
def health():
    """Vérifie l'état de fonctionnement de l'API et du modèle ML."""
    return {
        "status": "ok",
        "model": metadata.get("best_model", "Unknown"),
        "features": metadata.get("features", []),
        "database": "connected",
    }


@app.get("/metrics", tags=["Machine Learning"])
def get_metrics():
    """Renvoie les métriques de validation de tous les modèles comparés et le score final sur le test."""
    return metadata


@app.post("/predict", tags=["Prédiction"])
def predict(house: House):
    """Estime le prix d'un bien immobilier et enregistre la requête dans l'historique."""
    try:
        # Préparation du DataFrame d'entrée ordonné selon les features du modèle
        input_data = house.model_dump()
        df = pd.DataFrame([input_data])[metadata["features"]]

        # Prédiction (le modèle prédit MedHouseVal en centaines de milliers de $)
        pred_scaled = float(pipeline.predict(df)[0])
        price_usd = round(pred_scaled * 100_000, 2)

        # Enregistrement en base de données
        record_id = save_prediction(
            inputs_dict=input_data,
            price=price_usd,
            model_name=metadata.get("best_model", "HistGradientBoosting")
        )

        return {
            "id": record_id,
            "estimated_price_usd": price_usd,
            "estimated_price_formatted": f"{price_usd:,.2f} $",
            "model_used": metadata.get("best_model", "HistGradientBoosting"),
            "inputs": input_data,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la prédiction : {str(e)}",
        )


@app.post("/predict/batch", tags=["Prédiction"])
def predict_batch(batch: BatchHouseRequest):
    """Estime le prix de plusieurs biens immobiliers en lot."""
    if not batch.houses:
        raise HTTPException(status_code=400, detail="La liste des biens est vide.")

    rows = [h.model_dump() for h in batch.houses]
    df = pd.DataFrame(rows)[metadata["features"]]
    raw_preds = pipeline.predict(df)

    results = []
    for h_dict, pred in zip(rows, raw_preds):
        price = round(float(pred) * 100_000, 2)
        save_prediction(h_dict, price, metadata.get("best_model", "HistGradientBoosting"))
        results.append({
            "inputs": h_dict,
            "estimated_price_usd": price,
            "estimated_price_formatted": f"{price:,.2f} $",
        })

    return {"count": len(results), "predictions": results}


@app.get("/history", tags=["Historique"])
def history(
    limit: int = Query(default=20, ge=1, le=200, description="Nombre maximum de résultats"),
    offset: int = Query(default=0, ge=0, description="Décalage pour pagination")
):
    """Renvoie les estimations récemment enregistrées avec pagination."""
    lim = limit.default if hasattr(limit, "default") else limit
    off = offset.default if hasattr(offset, "default") else offset
    return fetch_history(limit=int(lim), offset=int(off))


@app.get("/stats", tags=["Historique"])
def stats():
    """Renvoie les statistiques agrégées de l'historique des estimations."""
    return fetch_stats()


@app.delete("/history", tags=["Historique"])
def clear_history():
    """Vide l'historique des estimations enregistrées."""
    count = delete_all_history()
    return {"status": "ok", "deleted_records": count}
