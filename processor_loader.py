"""
processor_loader.py
-------------------
Carica il processor da JSON (generato da train.py o dal notebook Colab).

Sostituisce il vecchio approccio con pickle che causava:
  AttributeError: Can't get attribute 'DataProcessor' on <module '__main__'>

Uso in api/main.py:
    from processor_loader import load_processor
    processor = load_processor("models/processor.json")

    # oppure, se hai ancora vecchi .pkl, usa load_processor_auto
    processor = load_processor_auto("models/")
"""

import json
import os
import pickle

import pandas as pd


class ProcessorProxy:
    """
    Oggetto leggero che riproduce l'interfaccia di DataProcessor
    usando solo i dati serializzati nel JSON.
    Compatibile con Explainer e con tutti gli endpoint dell'API.
    """

    def __init__(self, data: dict):
        # Le chiavi dei dizionari nel JSON sono sempre stringhe
        # (limite JSON), quindi le riconvertiamo al tipo originale.
        self.user_map      = {int(k): int(v) for k, v in data["user_map"].items()}
        self.movie_map     = {int(k): int(v) for k, v in data["movie_map"].items()}
        self.user_map_inv  = {int(k): int(v) for k, v in data["user_map_inv"].items()}
        self.movie_map_inv = {int(k): int(v) for k, v in data["movie_map_inv"].items()}
        self.num_users  = int(data["num_users"])
        self.num_movies = int(data["num_movies"])

        # ratings_df viene caricato separatamente (necessario per Explainer)
        self.ratings_df = None
        self._movies_df = None

    def attach_dataframes(self, ratings_df, movies_df):
        """
        Collega i DataFrame originali — necessari solo per Explainer.
        Se non usi la explainability puoi ignorare questo metodo.
        """
        self.ratings_df = ratings_df
        self._movies_df = movies_df

    def get_movie_title(self, idx: int) -> str:
        import logging
        logger = logging.getLogger(__name__)
        if self._movies_df is None:
            logger.warning(f"[PROCESSOR] get_movie_title({idx}): _movies_df is None")
            return "Unknown"
        mid = self.movie_map_inv.get(idx)
        if mid is None:
            logger.warning(f"[PROCESSOR] get_movie_title({idx}): idx not in movie_map_inv")
            return "Unknown"
        # Assicura che movieId sia int per la comparazione
        mid = int(mid)
        row = self._movies_df[self._movies_df["movieId"].astype(int) == mid]
        if len(row) == 0:
            logger.warning(f"[PROCESSOR] get_movie_title({idx}): movieId={mid} (int) not found in movies_df (searched {len(self._movies_df)} rows)")
            # Log dei movieId disponibili nei primi 5
            available_ids = self._movies_df["movieId"].astype(int).head().tolist()
            logger.debug(f"[PROCESSOR]   Sample movieIds in movies_df: {available_ids}")
            return "Unknown"
        title = row["title"].values[0]
        logger.debug(f"[PROCESSOR] get_movie_title({idx}) → movieId={mid} → '{title}'")
        return title

    def get_movie_genres(self, idx: int) -> list:
        import logging
        logger = logging.getLogger(__name__)
        if self._movies_df is None:
            logger.warning(f"[PROCESSOR] get_movie_genres({idx}): _movies_df is None")
            return []
        mid = self.movie_map_inv.get(idx)
        if mid is None:
            logger.warning(f"[PROCESSOR] get_movie_genres({idx}): idx not in movie_map_inv")
            return []
        # Assicura che movieId sia int per la comparazione
        mid = int(mid)
        row = self._movies_df[self._movies_df["movieId"].astype(int) == mid]
        if len(row) == 0:
            logger.warning(f"[PROCESSOR] get_movie_genres({idx}): movieId={mid} (int) not found in movies_df")
            return []
        genres = row["genres"].values[0].split("|") if pd.notna(row["genres"].values[0]) else []
        logger.debug(f"[PROCESSOR] get_movie_genres({idx}) → movieId={mid} → {genres}")
        return genres


def load_processor(json_path: str) -> ProcessorProxy:
    """Carica il processor dal file JSON."""
    with open(json_path) as f:
        data = json.load(f)
    return ProcessorProxy(data)


def load_processor_auto(model_dir: str) -> ProcessorProxy:
    """
    Strategia automatica:
    1. Prova processor.json  (nuovo formato, raccomandato)
    2. Fallback a processor.pkl  (vecchio formato pickle)
       — funziona solo se DataProcessor è importabile nel contesto corrente
    """
    json_path = os.path.join(model_dir, "processor.json")
    pkl_path  = os.path.join(model_dir, "processor.pkl")

    if os.path.exists(json_path):
        print(f"[loader] Loading processor from {json_path}")
        return load_processor(json_path)

    if os.path.exists(pkl_path):
        print(f"[loader] processor.json not found, trying pickle: {pkl_path}")
        # Import qui così il pickle trova la classe
        from recommender.dataset import DataProcessor  # noqa: F401
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    raise FileNotFoundError(
        f"Nessun processor trovato in {model_dir}.\n"
        "Esegui prima il training: make train  (oppure esegui il notebook Colab)"
    )
