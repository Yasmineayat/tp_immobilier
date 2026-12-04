# TP2 – Prédiction du Prix d'un Bien Immobilier (California Housing)

Ce projet implémente de bout en bout une application web intelligente capable d'estimer la valeur marchande d'un bien immobilier en Californie à partir de ses caractéristiques socio-économiques et géographiques.

---

## 🏛️ Architecture de l'Application

L'application repose sur une architecture moderne en 3 couches découplées :

```
[ Frontend (Streamlit) ]  <--- HTTP / REST --->  [ Backend (FastAPI) ]
  • Formulaire interactif                           • Validation Pydantic
  • Cartographie temps réel                         • Pipeline Scikit-Learn
  • Suivi des métriques ML                          • Persistence SQLite / PostgreSQL
  • Historique & Export CSV
```

| Couche | Technologie | Rôle |
|---|---|---|
| **Frontend** | Streamlit | Formulaire ergonomique, carte dynamique, comparateur de métriques et historique |
| **Backend** | FastAPI + Pydantic | Validation rigoureuse des données, inférence du modèle, exposition REST et documentation Swagger |
| **Modèle ML** | Scikit-learn + Joblib | Pipeline reproductible (Imputation + Normalisation + HistGradientBoosting) |
| **Base de Données** | SQLite (ou PostgreSQL en option) | Stockage persistant de l'historique de toutes les prédictions |

---

## 🧠 Méthodologie Machine Learning

### 1. Dataset & Exploration
- **Source :** California Housing (`sklearn.datasets.fetch_california_housing` ou fichier CSV local `data/california_housing.csv`).
- **Dimensions :** 20 640 observations, 8 variables explicatives et 1 variable cible (`MedHouseVal`).
- **Nettoyage :** Retrait des valeurs plafonnées à 5.0 (500 000 $), qui correspondent à une censure à droite du recensement de 1990 faussant l'apprentissage linéaire et ensembliste.

### 2. Prévention du *Data Leakage* (Division 70% / 15% / 15%)
- Les données sont partitionnées **avant** tout prétraitement :
  - **70 % Entraînement :** estimation des statistiques (`fit`) et ajustement des poids des modèles.
  - **15 % Validation :** comparaison objective et sélection du meilleur modèle.
  - **15 % Test :** évaluation finale non biaisée, sollicitée une seule fois.
- Aucun calcul (moyenne, écart-type, médiane d'imputation) n'a fuité depuis la validation ou le test vers l'entraînement.

### 3. Pipeline Reproductible
Le pipeline scikit-learn encapsule :
1. `SimpleImputer(strategy="median")` : imputation robuste des valeurs manquantes.
2. `StandardScaler()` : standardisation centrée-réduite des caractéristiques.
3. `HistGradientBoostingRegressor` (modèle retenu) : algorithme d'arbres de décision par gradient boosting rapide et robuste aux non-linéarités.

### 4. Résultats Comparatifs (sur le jeu de validation)

| Modèle | MAE (x 100k$) | RMSE (x 100k$) | $R^2$ Score |
|---|:---:|:---:|:---:|
| **Linear Regression** | 0.4760 | 0.6356 | 0.5723 |
| **Ridge Regression** | 0.4760 | 0.6356 | 0.5723 |
| **Random Forest (200 arbres)** | 0.3096 | 0.4595 | 0.7765 |
| **HistGradientBoosting (Retenu)** | **0.2953** | **0.4298** | **0.8045** |

- **Performance finale sur le jeu de test :**
  - **$R^2$ Score :** `0.7924`
  - **RMSE :** `0.4423`
  - **MAE :** `0.2975`

---

## 🚀 Installation & Démarrage

### 1. Cloner ou ouvrir le projet
Ouvrez un terminal dans le répertoire `tp2/` :

```bash
cd tp2
```

### 2. Environnement Virtuel & Dépendances
Activez l'environnement virtuel existant ou créez-en un nouveau :

```bash
# Sur Windows :
.\venv\Scripts\activate

# Sur Linux/Mac :
source venv/bin/activate

# Installation des dépendances :
pip install -r requirements.txt
```

### 3. Entraîner le Modèle ML
Cette étape lit les données, effectue le split 70/15/15, compare les 4 modèles et sauvegarde le meilleur pipeline dans `model/pipeline.joblib` :

```bash
python train.py
```

### 4. Lancer l'API REST FastAPI
Dans un terminal :

```bash
uvicorn api.main:app --reload --port 8000
```
- Documentation Swagger interactive : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Spécification OpenAPI : [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

### 5. Lancer l'Interface Web Streamlit
Dans un second terminal :

```bash
streamlit run frontend/app.py
```
L'interface s'ouvre automatiquement à l'adresse : [http://localhost:8501](http://localhost:8501)

---

## 📡 Endpoints de l'API REST

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/health` | Vérifie l'état de santé du service et le modèle chargé |
| `GET` | `/metrics` | Retourne les scores de validation de tous les modèles et le score de test |
| `POST` | `/predict` | Estime le prix pour un bien et l'enregistre en base |
| `POST` | `/predict/batch` | Prédiction par lot pour une liste de logements |
| `GET` | `/history` | Liste les estimations passées avec pagination (`limit`, `offset`) |
| `GET` | `/stats` | Statistiques globales (nombre d'estimations, prix moyen, min, max) |
| `DELETE` | `/history` | Vide l'historique |

### Exemple de requête de prédiction (`POST /predict`) :

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "MedInc": 4.5,
       "HouseAge": 28.0,
       "AveRooms": 5.4,
       "AveBedrms": 1.05,
       "Population": 1400.0,
       "AveOccup": 3.0,
       "Latitude": 37.88,
       "Longitude": -122.23
     }'
```

**Réponse :**
```json
{
  "id": 1,
  "estimated_price_usd": 235600.0,
  "estimated_price_formatted": "235,600.00 $",
  "model_used": "HistGradientBoosting",
  "inputs": { ... }
}
```

---

## 🧪 Tests Automatisés

Le projet inclut une suite de tests unitaires et d'intégration couvrant le modèle, la validation Pydantic et l'API :

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 🗄️ Base de Données : SQLite ou PostgreSQL (Optionnel)

- **Par défaut :** Aucune configuration requise ! L'application utilise la base locale SQLite `history.db`.
- **Option PostgreSQL :** Si vous disposez d'une instance PostgreSQL (par exemple via Docker) :
  ```bash
  docker compose up -d
  set DATABASE_URL=postgresql://postgres:password@localhost:5432/housing_db
  uvicorn api.main:app --reload
  ```

---

## 📁 Structure du Projet

```
tp2/
├── api/
│   ├── database.py         # Abstraction DB (SQLite natif / PostgreSQL en option)
│   └── main.py             # API REST FastAPI + validation Pydantic + CORS
├── data/
│   └── california_housing.csv # Dataset complet (20 640 lignes)
├── frontend/
│   └── app.py              # Interface Streamlit multi-onglets (simulateur, métriques, historique, EDA)
├── model/
│   ├── metadata.json       # Métadonnées et scores de validation / test
│   └── pipeline.joblib     # Pipeline scikit-learn sérialisé
├── notebooks/
│   └── 01_exploration_et_modelisation.ipynb # Notebook Jupyter d'EDA et modélisation
├── tests/
│   ├── test_api.py         # Tests des endpoints et validation
│   └── test_model.py       # Tests du pipeline scikit-learn
├── docker-compose.yml      # Lancement rapide de PostgreSQL (optionnel)
├── .env.example            # Exemple de variables d'environnement
├── README.md               # Guide complet du projet
├── requirements.txt        # Dépendances Python
└── train.py                # Script d'entraînement, comparaison et sauvegarde
```
