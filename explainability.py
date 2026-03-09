"""
explainability.py - Generate human-readable explanations for recommendations.

Three explanation strategies:
  1. Similar movies the user already liked (embedding cosine similarity)
  2. Genre overlap between recommendation and user's taste profile
  3. Collaborative signal: users similar to you also liked this
"""
import logging
import torch
import numpy as np
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity
from recommender.dataset import DataProcessor
from recommender.model import RecommenderModel

logger = logging.getLogger(__name__)


class Explainer:
    def __init__(
        self,
        model: RecommenderModel,
        processor: DataProcessor,
        device: str = None,
    ):
        self.model = model
        self.processor = processor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

        # Precompute all embeddings once
        self._movie_embeddings: np.ndarray = None
        self._user_embeddings: np.ndarray = None

    def _get_movie_embeddings(self) -> np.ndarray:
        if self._movie_embeddings is None:
            idxs = torch.LongTensor(
                list(range(self.processor.num_movies))
            ).to(self.device)
            with torch.no_grad():
                self._movie_embeddings = (
                    self.model.get_movie_embedding(idxs).cpu().numpy()
                )
        return self._movie_embeddings

    def _get_user_embeddings(self) -> np.ndarray:
        if self._user_embeddings is None:
            idxs = torch.LongTensor(
                list(range(self.processor.num_users))
            ).to(self.device)
            with torch.no_grad():
                self._user_embeddings = (
                    self.model.get_user_embedding(idxs).cpu().numpy()
                )
        return self._user_embeddings

    # ------------------------------------------------------------------ #
    # Strategy 1 – Similar movies the user liked
    # ------------------------------------------------------------------ #
    def similar_movies_user_liked(
        self, user_id: int, target_movie_idx: int, top_n: int = 2
    ) -> List[str]:
        """Find movies in user history most similar to the target movie."""
        # Guard: ratings_df must have movie_idx column
        if self.processor.ratings_df is None:
            logger.warning("[Explainer] ratings_df is None — skipping strategy 1")
            return []
        if "movie_idx" not in self.processor.ratings_df.columns:
            logger.warning("[Explainer] ratings_df missing 'movie_idx' column — skipping strategy 1")
            return []

        movie_embs = self._get_movie_embeddings()
        target_emb = movie_embs[target_movie_idx].reshape(1, -1)

        user_ratings = self.processor.ratings_df[
            (self.processor.ratings_df["userId"] == user_id)
            & (self.processor.ratings_df["rating"] >= 3.5)
        ]
        if user_ratings.empty:
            logger.debug(f"[Explainer] strategy1: no liked ratings for user {user_id}")
            return []

        liked_idxs = user_ratings["movie_idx"].astype(int).tolist()
        liked_embs = movie_embs[liked_idxs]
        sims = cosine_similarity(target_emb, liked_embs)[0]

        top_indices = np.argsort(sims)[::-1][:top_n]
        logger.debug(f"[Explainer] strategy1: top sims = {[sims[i] for i in top_indices]}")

        reasons = []
        for i in top_indices:
            # FIX: lowered threshold from 0.5 → 0.1 to capture meaningful
            # but not identical embeddings, especially with small datasets
            if sims[i] > 0.1:
                m_idx = liked_idxs[i]
                title = self.processor.get_movie_title(m_idx)
                reasons.append(f"You liked **{title}**")
        return reasons

    # ------------------------------------------------------------------ #
    # Strategy 2 – Genre match with user taste profile
    # ------------------------------------------------------------------ #
    def genre_match_explanation(
        self, user_id: int, target_movie_idx: int
    ) -> List[str]:
        """Identify genres the user consistently enjoys."""
        if self.processor.ratings_df is None:
            logger.warning("[Explainer] ratings_df is None — skipping strategy 2")
            return []
        if "movie_idx" not in self.processor.ratings_df.columns:
            logger.warning("[Explainer] ratings_df missing 'movie_idx' column — skipping strategy 2")
            return []

        target_genres = set(self.processor.get_movie_genres(target_movie_idx))
        if not target_genres:
            logger.debug(f"[Explainer] strategy2: no genres for movie_idx={target_movie_idx}")
            return []

        user_ratings = self.processor.ratings_df[
            (self.processor.ratings_df["userId"] == user_id)
            & (self.processor.ratings_df["rating"] >= 3.5)
        ]
        if user_ratings.empty:
            return []

        # Count genre occurrences in liked movies
        genre_counts: Dict[str, int] = {}
        for m_idx in user_ratings["movie_idx"].astype(int):
            for g in self.processor.get_movie_genres(m_idx):
                genre_counts[g] = genre_counts.get(g, 0) + 1

        total_liked = len(user_ratings)
        logger.debug(f"[Explainer] strategy2: genre_counts={genre_counts}, total_liked={total_liked}")

        reasons = []
        for genre in target_genres:
            count = genre_counts.get(genre, 0)
            freq = count / total_liked if total_liked > 0 else 0
            # FIX: lowered threshold from 0.25 → 0.15, added fallback on
            # absolute count (≥2) so users with few ratings still get reasons
            if freq >= 0.15 or count >= 2:
                reasons.append(f"You enjoy **{genre}** films ({count} liked)")
        return reasons

    # ------------------------------------------------------------------ #
    # Strategy 3 – Collaborative signal
    # ------------------------------------------------------------------ #
    def similar_users_liked(
        self, user_id: int, target_movie_idx: int, top_n_users: int = 50
    ) -> List[str]:
        """Check if users with similar taste also liked this movie."""
        if user_id not in self.processor.user_map:
            logger.debug(f"[Explainer] strategy3: user_id={user_id} not in user_map")
            return []

        user_idx = self.processor.user_map[user_id]
        user_embs = self._get_user_embeddings()
        target_user_emb = user_embs[user_idx].reshape(1, -1)

        # Find most similar users
        sims = cosine_similarity(target_user_emb, user_embs)[0]
        sims[user_idx] = -1  # exclude self
        # FIX: enlarged pool from 20 → 50 to increase hit probability
        similar_user_idxs = np.argsort(sims)[::-1][:top_n_users]

        similar_user_ids = [
            self.processor.user_map_inv[i] for i in similar_user_idxs
        ]
        target_movie_id = self.processor.movie_map_inv.get(target_movie_idx)

        relevant = self.processor.ratings_df[
            (self.processor.ratings_df["userId"].isin(similar_user_ids))
            & (self.processor.ratings_df["movieId"] == target_movie_id)
            & (self.processor.ratings_df["rating"] >= 4.0)
        ]
        logger.debug(f"[Explainer] strategy3: {len(relevant)} similar users liked movieId={target_movie_id}")

        # FIX: lowered threshold from 3 → 1 so even a single strong signal
        # surfaces; the message adjusts grammatically based on count
        if len(relevant) >= 1:
            avg_rating = relevant["rating"].mean()
            n = len(relevant)
            label = "utente" if n == 1 else "utenti"
            return [
                f"**{n}** {label} con gusti simili lo ha valutato {avg_rating:.1f}/5 ⭐"
            ]
        return []

    # ------------------------------------------------------------------ #
    # Full explanation
    # ------------------------------------------------------------------ #
    def explain(self, user_id: int, target_movie_idx: int) -> Dict:
        """Combine all three strategies into a unified explanation."""
        r1 = self.similar_movies_user_liked(user_id, target_movie_idx)
        r2 = self.genre_match_explanation(user_id, target_movie_idx)
        r3 = self.similar_users_liked(user_id, target_movie_idx)

        logger.debug(f"[Explainer] explain(user={user_id}, movie_idx={target_movie_idx}): "
                     f"r1={r1} | r2={r2} | r3={r3}")

        reasons = r1 + r2 + r3

        if not reasons:
            reasons = ["This movie matches your overall taste profile."]

        title = self.processor.get_movie_title(target_movie_idx)
        genres = self.processor.get_movie_genres(target_movie_idx)

        return {
            "movie": title,
            "genres": genres,
            "explanations": reasons,
        }