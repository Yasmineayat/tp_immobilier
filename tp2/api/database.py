"""Module de base de données : stockage de l'historique des estimations.
Supporte SQLite en natif (aucun paquet additionnel requis) et PostgreSQL en option.
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_FILE = BASE_DIR / "history.db"
DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    """Crée une connexion à la base de données (SQLite par défaut, PostgreSQL si DATABASE_URL est fourni)."""
    if DATABASE_URL and DATABASE_URL.startswith("postgres"):
        try:
            import psycopg2
            return psycopg2.connect(DATABASE_URL)
        except ImportError:
            # Fallback vers SQLite si psycopg2 n'est pas installé
            pass
    return sqlite3.connect(DB_FILE)


def init_db():
    """Initialise la table history si elle n'existe pas et gère les migrations de colonnes."""
    with closing(get_connection()) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    inputs TEXT NOT NULL,
                    price REAL NOT NULL,
                    model_name TEXT DEFAULT 'HistGradientBoosting'
                )
            """)
            # Migration automatique si la table existait avec l'ancien schéma sans model_name
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(history)")
            columns = [row[1] for row in cursor.fetchall()]
            if "model_name" not in columns:
                conn.execute("ALTER TABLE history ADD COLUMN model_name TEXT DEFAULT 'HistGradientBoosting'")


# Initialisation au chargement
init_db()


def save_prediction(inputs_dict: Dict[str, Any], price: float, model_name: str = "HistGradientBoosting") -> int:
    """Enregistre une nouvelle prédiction dans l'historique."""
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO history (created_at, inputs, price, model_name)
                VALUES (?, ?, ?, ?)
                """,
                (now_str, json.dumps(inputs_dict), float(price), str(model_name))
            )
            return cursor.lastrowid or 0


def fetch_history(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """Récupère les dernières estimations triées par date décroissante."""
    lim = int(limit.default if hasattr(limit, "default") else limit)
    off = int(offset.default if hasattr(offset, "default") else offset)
    with closing(get_connection()) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, created_at, inputs, price, model_name
            FROM history
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (lim, off)
        )
        rows = cursor.fetchall()

    results = []
    for row in rows:
        record_id, created_at, inputs_str, price, model_name = row
        try:
            inp = json.loads(inputs_str)
        except Exception:
            inp = {}
        results.append({
            "id": record_id,
            "date": created_at,
            "inputs": inp,
            "price": price,
            "model_name": model_name or "HistGradientBoosting"
        })
    return results


def fetch_stats() -> Dict[str, Any]:
    """Calcule des statistiques globales sur l'historique."""
    with closing(get_connection()) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*), AVG(price), MIN(price), MAX(price) FROM history")
        count, avg_p, min_p, max_p = cursor.fetchone()

    if not count:
        return {"total_estimations": 0, "avg_price": 0.0, "min_price": 0.0, "max_price": 0.0}

    return {
        "total_estimations": count,
        "avg_price": round(avg_p, 2) if avg_p is not None else 0.0,
        "min_price": round(min_p, 2) if min_p is not None else 0.0,
        "max_price": round(max_p, 2) if max_p is not None else 0.0
    }


def delete_all_history() -> int:
    """Vide l'historique complet."""
    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM history")
            return cursor.rowcount
