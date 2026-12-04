# Rapport de TP2 : Prédiction du Prix d'un Bien Immobilier (California Housing)

**Master IASDR – Développement d'Applications d'Intelligence Artificielle**  
**Auteur :** Projet Étudiant  
**Date :** Novembre 2026  

---

## 📑 Table des Matières
1. [Introduction & Contexte du Projet](#1-introduction--contexte-du-projet)
2. [Compréhension des Données : Features & Target](#2-compréhension-des-données--features--target)
3. [Analyse Exploratoire des Données (EDA) & Nettoyage](#3-analyse-exploratoire-des-données-eda--nettoyage)
4. [Méthodologie Machine Learning & Prévention du Data Leakage](#4-méthodologie-machine-learning--prévention-du-data-leakage)
5. [Comparaison et Évaluation des Modèles de Régression](#5-comparaison-et-évaluation-des-modèles-de-régression)
6. [Pipeline de Prédiction Scikit-Learn](#6-pipeline-de-prédiction-scikit-learn)
7. [Architecture Globale & Technologies Utilisées](#7-architecture-globale--technologies-utilisées)
8. [Présentation des Interfaces Utilisateur & API](#8-présentation-des-interfaces-utilisateur--api)
9. [Conclusion & Perspectives](#9-conclusion--perspectives)

---

## 1. Introduction & Contexte du Projet

L'objectif de ce projet est de concevoir, développer et déployer de bout en bout une application web intelligente capable d'estimer la valeur marchande d'un bien immobilier en Californie à partir de ses caractéristiques physiques, démographiques et géographiques.

Le travail couvre l'intégralité du cycle de vie d'un projet d'IA appliquée :
- **Exploration et préparation des données tabulaires** (EDA, nettoyage des anomalies).
- **Entraînement et sélection de modèles de régression** sans fuite de données (*Data Leakage*).
- **Industrialisation via un pipeline reproductible** sérialisé avec Joblib.
- **Exposition du modèle via une API REST** robuste développée avec FastAPI et validée avec Pydantic.
- **Persistance des requêtes** dans une base de données relationnelle (SQLite / PostgreSQL).
- **Développement d'une interface graphique interactive** avec Streamlit intégrant cartographie et métriques.

---

## 2. Compréhension des Données : Features & Target

Le jeu de données utilisé est **California Housing**, issu du recensement de 1990 en Californie. Il comprend **20 640 blocs de recensement** (groupes d'habitations d'un même quartier).

### 2.1 Description des Caractéristiques Explicatives (*Features*)

| Variable | Type | Unité / Format | Description Concrète |
|---|:---:|:---:|---|
| **`MedInc`** | Flottant | Dizaines de milliers de $ ($10\,000$) | **Revenu médian des ménages** dans le bloc. Ex: `3.87` équivaut à un revenu médian annuel de $38\,700\ \$$ |
| **`HouseAge`** | Flottant | Années | **Âge médian des constructions** dans le quartier (compris entre 1 et 52 ans) |
| **`AveRooms`** | Flottant | Ratio (pièces / foyer) | **Nombre moyen de pièces** par habitation (salons, chambres, cuisine, etc.) |
| **`AveBedrms`** | Flottant | Ratio (chambres / foyer) | **Nombre moyen de chambres à coucher** par habitation |
| **`Population`** | Flottant | Nombre d'habitants | **Population totale** résidant dans le bloc de recensement |
| **`AveOccup`** | Flottant | Ratio (personnes / foyer) | **Nombre moyen d'occupants par ménage** ($\text{Population} / \text{Ménages}$) |
| **`Latitude`** | Flottant | Degrés décimaux (°N) | Coordonnée géographique nord du quartier (entre $32.5^\circ$ et $42.0^\circ$) |
| **`Longitude`** | Flottant | Degrés décimaux (°W) | Coordonnée géographique ouest du quartier (entre $-124.3^\circ$ et $-114.3^\circ$) |

### 2.2 La Variable Cible (*Target*) : `MedHouseVal`

- **`MedHouseVal`** représente la **valeur médiane des logements** du quartier, exprimée en **centaines de milliers de dollars ($100\,000\ \$$)**.
- Par exemple, une valeur prédite de `2.068` correspond à un prix immobilier moyen de **$206\,800\ \$$**.

---

## 3. Analyse Exploratoire des Données (EDA) & Nettoyage

### 3.1 Analyse Descriptive & Valeurs Manquantes

Le tableau statistique met en lumière les grandeurs caractéristiques du dataset :

| Feature | Count | Moyenne | Écart-type | Min | Médiane (50%) | Max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `MedInc` | 20 640 | 3.87 | 1.90 | 0.50 | 3.53 | 15.00 |
| `HouseAge` | 20 640 | 28.64 | 12.59 | 1.00 | 29.00 | 52.00 |
| `AveRooms` | 20 640 | 5.43 | 2.47 | 0.85 | 5.23 | 141.91 |
| `AveBedrms` | **20 433** | 1.10 | 0.48 | 0.33 | 1.05 | 34.07 |
| `Population` | 20 640 | 1 425.48 | 1 132.46 | 3.00 | 1 166.00 | 35 682.00 |
| `AveOccup` | 20 640 | 3.07 | 10.39 | 0.69 | 2.82 | 1 243.33 |
| `Latitude` | 20 640 | 35.63 | 2.14 | 32.54 | 34.26 | 41.95 |
| `Longitude` | 20 640 | -119.57 | 2.00 | -124.35 | -118.49 | -114.31 |
| **`MedHouseVal`** | 20 640 | 2.07 | 1.15 | 0.15 | 1.80 | **5.00** |

> **Observation sur les valeurs manquantes :** La variable `AveBedrms` comporte **207 valeurs manquantes**. Celles-ci sont traitées dans le pipeline d'apprentissage par une imputation médiane sans fuite d'information.

### 3.2 Détection de l'Anomalie de Plafonnement et Nettoyage

En visualisant l'histogramme de `MedHouseVal`, on observe un pic artificiel anormal à $5.0$ ($500\,000\ \$$). Lors du recensement de 1990, toutes les propriétés excédant $500\,000\ \$$ ont été censurées à droite et écrasées à $5.0$.

![Distribution de la variable cible avant et après nettoyage](figures/01_distribution_cible.png)

> **Décision de Nettoyage :** Laisser ces valeurs plafonnées biaise gravement l'apprentissage des régressions (qui apprennent une saturation artificielle). Nous avons donc filtré les observations où `MedHouseVal >= 5.0` :
> - **Lignes supprimées :** $992$ observations.
> - **Dataset exploitable :** $19\,648$ observations avec une variable cible continue et réaliste.

### 3.3 Matrice de Corrélation de Pearson

La matrice de corrélation révèle la relation linéaire entre chaque caractéristique et le prix médian :

![Matrice de corrélation de Pearson](figures/02_matrice_correlation.png)

- **`MedInc` (Revenu médian) :** Corrélation positive prépondérante ($r = +0.68$). C'est le prédicteur n°1 du prix de l'immobilier.
- **`AveRooms` (Pièces moyennes) :** Corrélation positive modérée ($r = +0.15$).
- **`HouseAge` :** Légère corrélation positive ($r = +0.11$).
- **`Latitude` & `Longitude` :** Corrélations linéaires modestes mais effets spatiaux non-linéaires majeurs (zones côtières chères vs zones intérieures).

### 3.4 Visualisation Spatiale des Prix en Californie

![Carte des prix de l'immobilier en Californie](figures/03_carte_prix_californie.png)

La carte met en évidence les pôles de prix élevés :
1. **Région de la baie de San Francisco** (Latitude $\sim 37.7^\circ$, Longitude $\sim -122.4^\circ$).
2. **Agglomération côtière de Los Angeles et San Diego** (Latitude $\sim 34^\circ$, Longitude $\sim -118^\circ$).
3. Les zones intérieures (Vallée Centrale) affichent des prix nettement inférieurs.

---

## 4. Méthodologie Machine Learning & Prévention du Data Leakage

### 4.1 Division 70 % / 15 % / 15 %

Pour obtenir une évaluation scientifiquement valide et rigoureuse :
- **Partitionnement avant tout calcul :** La division en 3 ensembles est effectuée directement sur le jeu de données brut avant toute imputation ou mise à l'échelle.
  - **Jeu d'Entraînement (*Train*, 70%) :** $13\,753$ observations. Sert à ajuster les paramètres du modèle (`fit`) et à calculer les statistiques du prétraitement.
  - **Jeu de Validation (*Validation*, 15%) :** $2\,947$ observations. Sert exclusivement à comparer et sélectionner le meilleur modèle de régression.
  - **Jeu de Test (*Test*, 15%) :** $2\,948$ observations. Séquestré et sollicité **une seule et unique fois** sur le modèle final pour estimer la performance de généralisation non biaisée.

```python
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test   = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
```

> **Pourquoi le Data Leakage est évité :**
> Si l'on calculait la moyenne d'imputation ou l'écart-type de standardisation sur l'ensemble complet avant le split, le modèle recevrait indirectement des informations sur la distribution des jeux de validation et de test. Grâce à l'utilisation du `Pipeline` Scikit-Learn, la méthode `fit` n'est invoquée **que sur `X_train`**.

---

## 5. Comparaison et Évaluation des Modèles de Régression

Quatre architectures de régression ont été entraînées sur le Train Set et évaluées sur le Validation Set :

1. **Régression Linéaire (`LinearRegression`) :** Modèle de base paramétrique servant de référence (*baseline*).
2. **Régression Ridge (`Ridge`) :** Modèle linéaire avec régularisation $L_2$ ($\alpha = 1.0$) pour contrôler la variance des coefficients.
3. **Forêt Aléatoire (`RandomForestRegressor`) :** Méthode d'ensemble par ensachage (*Bagging*) de 100 arbres de décision.
4. **Gradient Boosting par Histogrammes (`HistGradientBoostingRegressor`) :** Méthode d'ensemble par renforcement séquentiel (*Boosting*) basée sur la discrétisation en histogrammes (inspirée de LightGBM).

### 5.1 Métriques d'Évaluation Utilisées

- **MAE (Mean Absolute Error) :** Moyenne des erreurs absolues en centaines de milliers de dollars. Facilement interprétable en valeur monétaire.
- **RMSE (Root Mean Squared Error) :** Racine carrée de l'erreur quadratique moyenne. Pénalise sévèrement les erreurs importantes.
- **$R^2$ Score (Coefficient de détermination) :** Proportion de la variance de la cible expliquée par le modèle ($1.0$ = prédiction parfaite, $0.0$ = prédiction moyenne).

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i| \quad , \quad \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2} \quad , \quad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

### 5.2 Tableau Comparatif sur le Jeu de Validation (15%)

| Modèle | MAE (x 100k$) | RMSE (x 100k$) | $R^2$ Score | Temps d'entraînement |
|---|:---:|:---:|:---:|:---:|
| **Linear Regression** | 0.4760 | 0.6356 | 0.5723 | 0.1 s |
| **Ridge Regression** | 0.4760 | 0.6356 | 0.5723 | 0.1 s |
| **Random Forest (100 arbres)** | 0.3096 | 0.4611 | 0.7749 | 18.3 s |
| **HistGradientBoosting (Retenu)** | **0.2953** | **0.4298** | **0.8045** | **5.2 s** |

![Graphique comparatif des modèles de régression](figures/04_comparaison_modeles.png)

### 5.3 Justification du Choix du Modèle Final

Le modèle retenu est **`HistGradientBoostingRegressor`** pour les raisons suivantes :
1. **Performance supérieure :** Il obtient le plus haut coefficient $R^2$ ($0.8045$) et le plus faible RMSE ($0.4298$).
2. **Capture des non-linéarités spatiales :** Contrairement à la régression linéaire qui suppose un effet linéaire additif pour les coordonnées, les arbres de gradient boosting créent des segmentations géographiques fines (frontières côtières vs intérieures).
3. **Efficacité et légèreté :** Grâce au bining en histogrammes, il s'entraîne en seulement **$5.2\ \text{s}$** (plus de 3 fois plus vite que Random Forest) et produit un fichier sérialisé compact.

### 5.4 Évaluation Finale sur l'Ensemble de Test (15%)

Évalué une seule fois sur le jeu de test séquestré ($2\,948$ biens), le modèle confirme son excellente généralisation :
- **$R^2$ Score :** **`0.7924`** (près de 80 % de la variance expliquée).
- **RMSE :** **`0.4423`** ($\approx 44\,230\ \$$).
- **MAE :** **`0.2975`** ($\approx 29\,750\ \$$ d'écart moyen absolu).

---

## 6. Pipeline de Prédiction Scikit-Learn

Le pipeline reproductible est composé de trois étapes coordonnées :

```
[ Données Brutes ] 
        │
        ▼
[ SimpleImputer(strategy='median') ]  <-- Remplacement des valeurs manquantes
        │
        ▼
[ StandardScaler() ]                 <-- Centrage et réduction des variables
        │
        ▼
[ HistGradientBoostingRegressor() ]  <-- Prédiction du prix médian
        │
        ▼
[ Prix Estimé ($) ]
```

Le modèle entraîné est sérialisé sous `model/pipeline.joblib` accompagné d'un fichier de métadonnées `model/metadata.json` garantissant la traçabilité et le rechargement instantané par l'API sans recalcul.

---

## 7. Architecture Globale & Technologies Utilisées

L'application repose sur une **architecture client/serveur 3-tiers découplée** :

```
[ Frontend (Streamlit :8501) ]
  • Formulaire interactif avec Presets
  • Carte dynamique temps réel
  • Tableaux de bord de métriques ML
        │
        ▼ (Requêtes HTTP REST / JSON)
[ Backend (FastAPI :8000) ]
  • Validation Pydantic
  • Inférence du Pipeline Scikit-Learn (Joblib)
  • Documentation Swagger (/docs)
        │
        ▼
[ Base de Données ]
  • SQLite (history.db par défaut)
  • PostgreSQL (en option via Docker)
```

### Rôle et Justification de Chaque Technologie

| Composant | Technologie | Justification Technique |
|---|---|---|
| **Frontend** | **Streamlit** | Interface réactive en pur Python, intégration native de widgets interactifs, formulaires, cartes et graphiques Matplotlib sans complexité JS |
| **Backend API** | **FastAPI + Pydantic** | Performances asynchrones ultra-rapides, validation automatique des types et des bornes de saisie, documentation Swagger interactive générée automatiquement (`/docs`) |
| **Modèle ML** | **Scikit-learn + Joblib** | Standard de l'industrie pour les pipelines de régression tabulaire, sérialisation fiable et prédictions sous la milliseconde |
| **Base de Données** | **SQLite / PostgreSQL** | **SQLite** natif pour une exécution locale immédiate sans configuration, et **PostgreSQL** supporté via variable d'environnement pour un déploiement d'entreprise |

---

## 8. Présentation des Interfaces Utilisateur & API

### 8.1 L'Interface Web Streamlit (`frontend/app.py`)

L'interface graphique est structurée en 4 espaces fonctionnels :
1. **🔮 Simulateur d'Estimation :**
   - Sélecteur de villes de référence (*San Francisco*, *Los Angeles*, *San Diego*, *Sacramento*, *Fresno*) pour pré-remplir instantanément des valeurs cohérentes.
   - Formulaire en 2 colonnes avec explications contextuelles de chaque feature.
   - **Carte interactive dynamique** affichant le marqueur exact du bien en Californie.
   - Cartes métriques affichant le prix en **$\text{USD}$**, son équivalent indicatif en **$\text{EUR}$**, et la catégorie de standing du quartier.
2. **📊 Modèles & Performances ML :**
   - Tableau interactif des scores ($R^2$, RMSE, MAE) récupérés en direct depuis l'API.
   - Graphique comparatif des modèles et rappel de la méthode anti-fuite.
3. **🕒 Historique des Estimations :**
   - Tableau complet des estimations précédentes enregistrées en base.
   - Indicateurs KPI (nombre total d'estimations, prix moyen, min, max).
   - Bouton d'export des données au format **CSV**.
4. **🔍 Exploration du Dataset (EDA) :**
   - Visualisation directe de la distribution des prix et de la matrice de corrélation.

### 8.2 L'Interface API Swagger / OpenAPI (`http://127.0.0.1:8000/docs`)

FastAPI génère automatiquement une documentation interactive conforme à OpenAPI :
- **`GET /health`** : Vérifie l'état de l'API et le modèle actif.
- **`GET /metrics`** : Expose les métriques de validation et de test sous format JSON.
- **`POST /predict`** : Point d'entrée principal pour la prédiction unitaire avec validation Pydantic rigoureuse (rejet des entrées aberrantes ou négatives).
- **`POST /predict/batch`** : Inférence groupée sur un lot d'habitations.
- **`GET /history` & `DELETE /history`** : Consultation paginée et maintenance de l'historique en base de données.

---

## 9. Conclusion & Perspectives

Le projet répond point par point aux exigences académiques et techniques formulées :
- **Rigueur méthodologique :** Traitement complet des données, suppression du pic artificiel de censure à $500\,000\ \$$, et stricte étanchéité de la séparation Train/Val/Test (70/15/15).
- **Précision du modèle :** Le modèle `HistGradientBoosting` atteint un score $R^2$ de **$0.7924$** sur le jeu de test avec une erreur absolue moyenne sous les $30\,000\ \$$.
- **Architecture robuste :** Découplage clair entre présentation (Streamlit), logique métier d'inférence (FastAPI) et stockage persistant (SQLite/PostgreSQL).
- **Qualité logicielle :** Suite complète de tests unitaires validée avec succès (**9/9 tests au vert**).

**Perspectives d'amélioration future :**
- Intégration de variables spatiales dérivées (ex: distance euclidienne à la côte pacifique ou aux centres urbains majeurs).
- Déploiement conteneurisé complet avec Docker Compose (Streamlit + FastAPI + PostgreSQL).
