"""Entrainement : exploration, split 70/15/15, comparaison de modeles, sauvegarde du pipeline."""
import json
import tarfile
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BASE = Path(__file__).resolve().parent
CSV = BASE / "data" / "california_housing.csv"
TGZ = BASE / "cal_housing.tgz"
URL = "https://ndownloader.figshare.com/files/5976036"


def _from_tgz(path: Path) -> pd.DataFrame:
    """Lit l'archive originale et reconstruit les colonnes de fetch_california_housing."""
    with tarfile.open(path) as t:
        name = next(n for n in t.getnames() if n.endswith("cal_housing.data"))
        raw = pd.read_csv(t.extractfile(name), header=None, names=[
            "Longitude", "Latitude", "HouseAge", "TotalRooms", "TotalBedrms",
            "Population", "Households", "MedInc", "MedHouseVal"])
    return pd.DataFrame({
        "MedInc": raw["MedInc"],
        "HouseAge": raw["HouseAge"],
        "AveRooms": raw["TotalRooms"] / raw["Households"],
        "AveBedrms": raw["TotalBedrms"] / raw["Households"],
        "Population": raw["Population"],
        "AveOccup": raw["Population"] / raw["Households"],
        "Latitude": raw["Latitude"],
        "Longitude": raw["Longitude"],
        "MedHouseVal": raw["MedHouseVal"] / 100000,
    })


def load_data() -> pd.DataFrame:
    # 0) CSV fourni avec le projet (aucun telechargement necessaire)
    if CSV.exists():
        print("[*] Chargement depuis data/california_housing.csv")
        return pd.read_csv(CSV)
    # 1) fichier local deja present
    if TGZ.exists():
        print("[*] Chargement depuis cal_housing.tgz (local)")
        return _from_tgz(TGZ)
    # 2) telechargement avec un User-Agent de navigateur (evite le 403)
    try:
        print("[*] Telechargement du dataset...")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            TGZ.write_bytes(r.read())
        return _from_tgz(TGZ)
    except Exception as e:
        print("Telechargement direct impossible :", e)
        TGZ.unlink(missing_ok=True)
    # 3) methode standard de scikit-learn
    try:
        return fetch_california_housing(as_frame=True).frame
    except Exception as e:
        raise SystemExit(
            "\nImpossible de recuperer le dataset automatiquement.\n"
            f"1) Ouvrez {URL} dans votre navigateur (ou un autre reseau / VPN / partage de connexion)\n"
            f"2) Placez le fichier telecharge ici : {TGZ}\n"
            "3) Relancez : python train.py\n"
        ) from e


# 1. Chargement et exploration
df = load_data()
print("[*] Dimensions initiales :", df.shape)
print("\nValeurs manquantes :")
print(df.isna().sum())
print("\nStatistiques descriptives :")
print(df.describe().T[["count", "mean", "min", "50%", "max"]])

# Nettoyage : MedHouseVal est plafonne a 5.0 (valeurs censurees) -> on les retire
n_before = len(df)
df = df[df["MedHouseVal"] < 5.0].copy()
print(f"\nNettoyage : {n_before - len(df)} lignes supprimees (valeurs plafonnees a 5.0).")

X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

# 2. Split 70 / 15 / 15 (avant tout pretraitement => pas de fuite de donnees)
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED)
print(f"\nPartitionnement : Train={len(X_train)} (70%) | Validation={len(X_val)} (15%) | Test={len(X_test)} (15%)")


# 3. Pipelines : le pretraitement est ajuste UNIQUEMENT sur le train via fit()
def make_pipe(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


candidates = {
    "LinearRegression": make_pipe(LinearRegression()),
    "Ridge": make_pipe(Ridge(alpha=1.0)),
    "RandomForest": make_pipe(RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED)),
    "HistGradientBoosting": make_pipe(HistGradientBoostingRegressor(random_state=SEED)),
}


def metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


# 4. Comparaison sur la validation
print("\nEntrainement et comparaison sur la validation :")
val_results = {}
for name, pipe in candidates.items():
    print(f"  -> Entrainement de {name}...", end=" ", flush=True)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0
    val_results[name] = metrics(y_val, pipe.predict(X_val))
    print(f"Fini en {elapsed:.1f}s | R2: {val_results[name]['R2']:.4f} | RMSE: {val_results[name]['RMSE']:.4f}")

best_name = min(val_results, key=lambda n: val_results[n]["RMSE"])
best = candidates[best_name]
print(f"\n[+] Meilleur modele retenu : {best_name}")

# 5. Evaluation finale UNE SEULE FOIS sur le test
test_metrics = metrics(y_test, best.predict(X_test))
print(f"[+] Score final sur le Jeu de Test (15%) :")
print(f"    - R2   : {test_metrics['R2']:.4f}")
print(f"    - RMSE : {test_metrics['RMSE']:.4f} (x 100k$)")
print(f"    - MAE  : {test_metrics['MAE']:.4f} (x 100k$)")

# 6. Sauvegarde
(BASE / "model").mkdir(exist_ok=True)
joblib.dump(best, BASE / "model" / "pipeline.joblib")
with open(BASE / "model" / "metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "best_model": best_name,
        "features": list(X.columns),
        "validation": val_results,
        "test": test_metrics,
    }, f, indent=2)
print("\n[OK] Pipeline sauvegarde dans model/pipeline.joblib et model/metadata.json")
