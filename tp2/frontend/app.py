"""Interface utilisateur Streamlit pour l'estimation immobilière (California Housing).
Lancement : streamlit run frontend/app.py
"""
import os
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Configuration de la page
st.set_page_config(
    page_title="California Real Estate AI | Estimateur de Prix",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constantes & Chemins
DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "california_housing.csv"

# Préréglages pour villes californiennes connues
PRESETS = {
    "Saisie Manuelle": None,
    "San Francisco (Bay Area - Haut de gamme)": {
        "MedInc": 8.5,
        "HouseAge": 38.0,
        "AveRooms": 6.2,
        "AveBedrms": 1.05,
        "Population": 1200.0,
        "AveOccup": 2.4,
        "Latitude": 37.77,
        "Longitude": -122.42,
    },
    "Los Angeles (Quartier résidentiel)": {
        "MedInc": 5.2,
        "HouseAge": 30.0,
        "AveRooms": 5.4,
        "AveBedrms": 1.08,
        "Population": 1800.0,
        "AveOccup": 3.1,
        "Latitude": 34.05,
        "Longitude": -118.25,
    },
    "San Diego (Zone côtière)": {
        "MedInc": 6.1,
        "HouseAge": 24.0,
        "AveRooms": 5.8,
        "AveBedrms": 1.02,
        "Population": 1400.0,
        "AveOccup": 2.7,
        "Latitude": 32.71,
        "Longitude": -117.16,
    },
    "Sacramento (Capitale - Intérieur des terres)": {
        "MedInc": 3.8,
        "HouseAge": 25.0,
        "AveRooms": 5.1,
        "AveBedrms": 1.04,
        "Population": 1600.0,
        "AveOccup": 2.9,
        "Latitude": 38.58,
        "Longitude": -121.49,
    },
    "Fresno (Zone agricole / abordable)": {
        "MedInc": 2.6,
        "HouseAge": 22.0,
        "AveRooms": 4.8,
        "AveBedrms": 1.10,
        "Population": 2100.0,
        "AveOccup": 3.5,
        "Latitude": 36.74,
        "Longitude": -119.78,
    },
}

# --- BARRE LATÉRALE ---
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/exterior.png", width=110)
    st.title("California Housing AI")
    st.caption("TP2 - Développement d'Applications d'Intelligence Artificielle")
    st.divider()

    api_url = st.text_input("URL du Backend FastAPI", value=DEFAULT_API_URL)

    # Test de connectivité API
    api_online = False
    model_name = "Inconnu"
    try:
        r = requests.get(f"{api_url}/health", timeout=3)
        if r.status_code == 200:
            api_online = True
            model_name = r.json().get("model", "N/A")
    except Exception:
        api_online = False

    if api_online:
        st.success(f"🟢 **API connectée**\n\nModèle actif : `{model_name}`")
    else:
        st.error("🔴 **API hors ligne**\n\nLancez le backend :\n`uvicorn api.main:app --reload`")

    st.divider()
    st.markdown("""
    **Architecture du système :**
    - 🌐 **Frontend :** Streamlit
    - ⚡ **Backend :** FastAPI + Pydantic
    - 🤖 **Modèle :** Pipeline scikit-learn
    - 🗄️ **Base de données :** SQLite / PostgreSQL
    """)


# --- EN-TÊTE PRINCIPAL ---
st.title("🏡 Estimation du Prix d'un Bien Immobilier")
st.markdown(
    "Application de Machine Learning complète estimant la valeur marchande d'un logement en Californie "
    "à partir de ses caractéristiques démographiques et géographiques."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Simulateur d'Estimation",
    "📊 Modèles & Performances ML",
    "🕒 Historique des Prédictions",
    "🔍 Exploration du Dataset (EDA)"
])


# ==============================================================================
# ONGLET 1 : FORMULAIRE D'ESTIMATION
# ==============================================================================
with tab1:
    st.subheader("Paramètres du logement")

    col_preset, col_info = st.columns([2, 3])
    with col_preset:
        preset_choice = st.selectbox("🎯 Choisir un profil / ville type :", list(PRESETS.keys()))
    with col_info:
        st.info("💡 Les profils pré-remplissent automatiquement des valeurs réalistes pour différentes régions de Californie.")

    preset_vals = PRESETS.get(preset_choice)

    with st.form("house_form"):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("##### 💼 Facteurs Économiques & Logement")
            med_inc = st.number_input(
                "Revenu médian du quartier (en dizaines de milliers de $)",
                min_value=0.1, max_value=20.0,
                value=float(preset_vals["MedInc"] if preset_vals else 4.5),
                step=0.1,
                help="Ex: 4.5 correspond à 45 000 $ annuels."
            )
            house_age = st.slider(
                "Âge médian des logements (années)",
                min_value=1.0, max_value=100.0,
                value=float(preset_vals["HouseAge"] if preset_vals else 28.0),
                step=1.0
            )
            ave_rooms = st.number_input(
                "Nombre moyen de pièces par logement",
                min_value=0.5, max_value=30.0,
                value=float(preset_vals["AveRooms"] if preset_vals else 5.4),
                step=0.1
            )
            ave_bedrms = st.number_input(
                "Nombre moyen de chambres par logement",
                min_value=0.2, max_value=10.0,
                value=float(preset_vals["AveBedrms"] if preset_vals else 1.05),
                step=0.05
            )

        with c2:
            st.markdown("##### 📍 Démographie & Coordonnées")
            population = st.number_input(
                "Population du bloc de quartier",
                min_value=10.0, max_value=40000.0,
                value=float(preset_vals["Population"] if preset_vals else 1400.0),
                step=50.0
            )
            ave_occup = st.number_input(
                "Nombre moyen d'occupants par foyer",
                min_value=0.5, max_value=20.0,
                value=float(preset_vals["AveOccup"] if preset_vals else 3.0),
                step=0.1
            )
            lat = st.number_input(
                "Latitude (Californie : 32.5° à 42.0°)",
                min_value=32.0, max_value=42.5,
                value=float(preset_vals["Latitude"] if preset_vals else 37.77),
                step=0.01
            )
            lon = st.number_input(
                "Longitude (Californie : -124.5° à -114.0°)",
                min_value=-125.0, max_value=-114.0,
                value=float(preset_vals["Longitude"] if preset_vals else -122.42),
                step=0.01
            )

        submit_btn = st.form_submit_button("🚀 Estimer le Prix du Bien", use_container_width=True, type="primary")

    # Carte de localisation
    st.markdown("##### 🗺️ Localisation géographique sélectionnée")
    map_df = pd.DataFrame([{"lat": lat, "lon": lon}])
    st.map(map_df, zoom=6)

    if submit_btn:
        if not api_online:
            st.error("⚠️ Impossible d'effectuer la prédiction : l'API FastAPI n'est pas joignable.")
        else:
            payload = {
                "MedInc": float(med_inc),
                "HouseAge": float(house_age),
                "AveRooms": float(ave_rooms),
                "AveBedrms": float(ave_bedrms),
                "Population": float(population),
                "AveOccup": float(ave_occup),
                "Latitude": float(lat),
                "Longitude": float(lon),
            }

            with st.spinner("Calcul de l'estimation via le pipeline de Machine Learning..."):
                try:
                    res = requests.post(f"{api_url}/predict", json=payload, timeout=10)
                    if res.status_code == 200:
                        data = res.json()
                        price_usd = data["estimated_price_usd"]
                        price_eur = price_usd * 0.92  # Taux indicatif

                        st.success("✅ Estimation calculée avec succès et enregistrée dans l'historique !")

                        # Affichage sous forme de grandes cartes métriques
                        m1, m2, m3 = st.columns(3)
                        with m1:
                            st.metric(
                                label="💵 Prix Estimé (USD)",
                                value=f"{price_usd:,.0f} $"
                            )
                        with m2:
                            st.metric(
                                label="💶 Équivalent Estimé (EUR)",
                                value=f"{price_eur:,.0f} €"
                            )
                        with m3:
                            # Standing calculé
                            if price_usd > 350_000:
                                standing = "🌟 Marché Très Prisé / Luxe"
                            elif price_usd > 200_000:
                                standing = "🏘️ Gamme Moyenne Supérieure"
                            else:
                                standing = "🏡 Marché Abordable"
                            st.metric(label="🏷️ Catégorie Marché", value=standing)

                        # Détails additionnels
                        st.caption(f"ID d'enregistrement : #{data.get('id', 'N/A')} | Modèle : {data.get('model_used', 'N/A')}")
                    else:
                        st.error(f"Erreur renvoyée par l'API : {res.text}")
                except Exception as e:
                    st.error(f"Erreur de communication : {e}")


# ==============================================================================
# ONGLET 2 : MÉTROLOGIE & COMPARATIF ML
# ==============================================================================
with tab2:
    st.subheader("Comparaison des Modèles & Méthodologie")

    st.markdown("""
    Dans le cadre de ce TP, **quatre modèles de régression** ont été comparés sur un jeu de validation dédié 
    selon une division stricte **70 % Entraînement / 15 % Validation / 15 % Test** sans fuite de données (*data leakage*).
    """)

    if api_online:
        try:
            metrics_data = requests.get(f"{api_url}/metrics", timeout=5).json()
            val_results = metrics_data.get("validation", {})
            test_results = metrics_data.get("test", {})
            best_mod = metrics_data.get("best_model", "N/A")

            # Tableau comparatif
            df_comp = pd.DataFrame(val_results).T
            df_comp = df_comp[["R2", "RMSE", "MAE"]]

            c_table, c_chart = st.columns([1, 1])

            with c_table:
                st.markdown("##### 📋 Résultats sur le Jeu de Validation (15 %)")
                st.dataframe(
                    df_comp.style.highlight_max(subset=["R2"], color="#d4edda")
                                  .highlight_min(subset=["RMSE", "MAE"], color="#d4edda")
                                  .format("{:.4f}"),
                    use_container_width=True
                )

                st.success(f"🏆 **Meilleur modèle retenu : `{best_mod}`** (sélectionné sur le plus faible RMSE de validation).")

                st.markdown("##### 🎯 Évaluation Finale sur l'Ensemble de Test (15 %)")
                st.markdown(
                    f"- **$R^2$ Score :** `{test_results.get('R2', 0):.4f}`\n"
                    f"- **RMSE :** `{test_results.get('RMSE', 0):.4f}` (x 100k$)\n"
                    f"- **MAE :** `{test_results.get('MAE', 0):.4f}` (x 100k$)"
                )

            with c_chart:
                st.markdown("##### 📊 Comparatif $R^2$ et RMSE")
                fig, ax = plt.subplots(figsize=(6, 4))
                x = np.arange(len(df_comp))
                width = 0.35

                ax.bar(x - width/2, df_comp["R2"], width, label="$R^2$ Score (plus haut = meilleur)", color="#2b5c8f")
                ax.bar(x + width/2, df_comp["RMSE"], width, label="RMSE (plus bas = meilleur)", color="#e07a5f")

                ax.set_xticks(x)
                ax.set_xticklabels(df_comp.index, rotation=15, ha="right")
                ax.set_ylim(0, 1.0)
                ax.legend(loc="upper left")
                ax.grid(axis="y", linestyle="--", alpha=0.5)
                st.pyplot(fig)

        except Exception as e:
            st.warning(f"Impossible de récupérer les métriques depuis l'API : {e}")
    else:
        st.warning("Connectez l'API pour charger les métriques du modèle.")

    st.divider()
    st.markdown("### 🛡️ Prévention du Data Leakage (Fuite de Données)")
    st.info("""
    - **Split 70 / 15 / 15 avant tout calcul :** Le partitionnement est opéré directement sur le jeu de données brut.
    - **Pipeline Scikit-Learn :** L'imputation des valeurs manquantes (`SimpleImputer(strategy='median')`) et la standardisation (`StandardScaler()`) sont calculées **uniquement** sur le jeu d'entraînement (`fit`) puis appliquées sans recalcul sur les jeux de validation et test (`transform`).
    - **Évaluation unique du test :** L'ensemble de test n'a été utilisé qu'une seule fois après la sélection définitive du modèle pour certifier sa capacité de généralisation réelle.
    """)


# ==============================================================================
# ONGLET 3 : HISTORIQUE DES ESTIMATIONS
# ==============================================================================
with tab3:
    st.subheader("Historique des Estimations Enregistrées")

    if api_online:
        col_btn1, col_btn2, _ = st.columns([1, 1, 3])
        with col_btn1:
            refresh_btn = st.button("🔄 Actualiser")
        with col_btn2:
            clear_btn = st.button("🗑️ Vider l'Historique", type="secondary")

        if clear_btn:
            try:
                requests.delete(f"{api_url}/history", timeout=5)
                st.success("Historique effacé avec succès.")
            except Exception as e:
                st.error(f"Erreur : {e}")

        # Statistiques
        try:
            stats_res = requests.get(f"{api_url}/stats", timeout=5).json()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Estimations", stats_res.get("total_estimations", 0))
            k2.metric("Prix Moyen", f"{stats_res.get('avg_price', 0):,.0f} $")
            k3.metric("Prix Minimum", f"{stats_res.get('min_price', 0):,.0f} $")
            k4.metric("Prix Maximum", f"{stats_res.get('max_price', 0):,.0f} $")
        except Exception:
            pass

        # Liste des estimations
        try:
            hist_res = requests.get(f"{api_url}/history?limit=50", timeout=5).json()
            if hist_res:
                flat_data = []
                for item in hist_res:
                    row = {
                        "ID": item["id"],
                        "Date": item["date"],
                        "Prix ($)": f"{item['price']:,.0f} $",
                        "Modèle": item.get("model_name", "N/A"),
                        "Revenu Médian": item["inputs"].get("MedInc"),
                        "Âge Maison": item["inputs"].get("HouseAge"),
                        "Pièces Moy.": item["inputs"].get("AveRooms"),
                        "Latitude": item["inputs"].get("Latitude"),
                        "Longitude": item["inputs"].get("Longitude"),
                    }
                    flat_data.append(row)

                df_history = pd.DataFrame(flat_data)
                st.dataframe(df_history, use_container_width=True)

                # Export CSV
                csv_bytes = df_history.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Télécharger l'historique en CSV",
                    data=csv_bytes,
                    file_name="historique_estimations_immobilier.csv",
                    mime="text/csv",
                )
            else:
                st.info("Aucune estimation enregistrée pour le moment. Réalisez une estimation dans le premier onglet !")
        except Exception as e:
            st.error(f"Erreur de récupération : {e}")
    else:
        st.warning("L'API doit être démarrée pour consulter la base de données d'historique.")


# ==============================================================================
# ONGLET 4 : EXPLORATION DU DATASET (EDA)
# ==============================================================================
with tab4:
    st.subheader("Exploration du Dataset California Housing")

    if CSV_PATH.exists():
        df_raw = pd.read_csv(CSV_PATH)
        st.markdown(f"**Dimensions du dataset :** {df_raw.shape[0]:,} lignes, {df_raw.shape[1]} colonnes.")

        st.dataframe(df_raw.head(8), use_container_width=True)

        eda1, eda2 = st.columns(2)

        with eda1:
            st.markdown("##### 💰 Distribution de la Variable Cible (`MedHouseVal`)")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            ax1.hist(df_raw["MedHouseVal"] * 100_000, bins=40, color="#457b9d", edgecolor="black", alpha=0.7)
            ax1.set_xlabel("Prix en $ USD")
            ax1.set_ylabel("Fréquence")
            ax1.grid(axis="y", linestyle="--", alpha=0.5)
            st.pyplot(fig1)
            st.caption("Remarque : Le dataset original présente un plafonnement à 5.0 (500 000 $) qui a été nettoyé lors de l'entraînement.")

        with eda2:
            st.markdown("##### 🔗 Corrélations avec le Prix (`MedHouseVal`)")
            corr = df_raw.corr()["MedHouseVal"].sort_values(ascending=False).drop("MedHouseVal")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            corr.plot(kind="barh", ax=ax2, color="#2a9d8f")
            ax2.set_xlabel("Coefficient de corrélation de Pearson")
            ax2.grid(axis="x", linestyle="--", alpha=0.5)
            st.pyplot(fig2)
            st.caption("Le revenu médian (MedInc) est de loin la variable la plus prédictive (corrélation > 0.68).")
    else:
        st.info("Fichier CSV non trouvé dans `data/california_housing.csv`.")
