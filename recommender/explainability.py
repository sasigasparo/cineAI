"""
explainability.py - Generate human-readable explanations for recommendations.

Three explanation strategies:
  1. Similar movies the user already liked (embedding cosine similarity)
  2. Genre overlap between recommendation and user's taste profile
  3. Collaborative signal: users similar to you also liked this

New fields surfaced in explain() output:
  - similarity_pct  : % match vs most similar liked movie (from inference)
  - confidence      : "high" / "medium" / "low"
  - mood_tag        : dominant genre from user's recent activity
  - alternatives    : 2 similar films the user could also try
"""
import logging
import torch
import numpy as np
from typing import List, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity
from recommender.model import RecommenderModel

logger = logging.getLogger(__name__)


class Explainer:
    def __init__(self, model: RecommenderModel, processor, device: str = None):
        self.model = model
        self.processor = processor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

        self._movie_embeddings: np.ndarray = None
        self._user_embeddings:  np.ndarray = None

    # ------------------------------------------------------------------ #
    # Embedding helpers
    # ------------------------------------------------------------------ #
    def _get_movie_embeddings(self) -> np.ndarray:
        if self._movie_embeddings is None:
            idxs = torch.LongTensor(list(range(self.processor.num_movies))).to(self.device)
            with torch.no_grad():
                self._movie_embeddings = self.model.get_movie_embedding(idxs).cpu().numpy()
        return self._movie_embeddings

    def _get_user_embeddings(self) -> np.ndarray:
        if self._user_embeddings is None:
            idxs = torch.LongTensor(list(range(self.processor.num_users))).to(self.device)
            with torch.no_grad():
                self._user_embeddings = self.model.get_user_embedding(idxs).cpu().numpy()
        return self._user_embeddings

    # ------------------------------------------------------------------ #
    # Internal: liked movie indices from either source
    # ------------------------------------------------------------------ #
    def _get_liked_movie_idxs(
        self,
        user_id: int,
        personal_ratings: Optional[List[dict]],
        min_rating: float = 3.5,
    ) -> List[int]:
        if personal_ratings:
            idxs = []
            for r in personal_ratings:
                if r.get("rating", 0) >= min_rating:
                    mid = r.get("movie_id")
                    if mid and mid in self.processor.movie_map:
                        idxs.append(self.processor.movie_map[mid])
            return idxs

        if self.processor.ratings_df is None:
            return []
        if "movie_idx" not in self.processor.ratings_df.columns:
            logger.warning("[Explainer] ratings_df missing 'movie_idx'")
            return []

        rows = self.processor.ratings_df[
            (self.processor.ratings_df["userId"] == user_id)
            & (self.processor.ratings_df["rating"] >= min_rating)
        ]
        return rows["movie_idx"].dropna().astype(int).tolist()

    # ------------------------------------------------------------------ #
    # Strategy 1 — Similar movies the user liked
    # ------------------------------------------------------------------ #
    def similar_movies_user_liked(
        self,
        user_id: int,
        target_movie_idx: int,
        top_n: int = 2,
        personal_ratings: Optional[List[dict]] = None,
    ) -> List[str]:
        liked_idxs = self._get_liked_movie_idxs(user_id, personal_ratings)
        if not liked_idxs:
            return []

        movie_embs = self._get_movie_embeddings()
        target_emb = movie_embs[target_movie_idx].reshape(1, -1)
        liked_embs = movie_embs[liked_idxs]
        sims       = cosine_similarity(target_emb, liked_embs)[0]

        top_indices = np.argsort(sims)[::-1][:top_n]
        return [
            f"You liked **{self.processor.get_movie_title(liked_idxs[i])}**"
            for i in top_indices
            if sims[i] > 0.1
        ]

    # ------------------------------------------------------------------ #
    # Strategy 2 — Genre match
    # ------------------------------------------------------------------ #
    def genre_match_explanation(
        self,
        user_id: int,
        target_movie_idx: int,
        personal_ratings: Optional[List[dict]] = None,
    ) -> List[str]:
        target_genres = set(self.processor.get_movie_genres(target_movie_idx))
        if not target_genres:
            return []

        liked_idxs = self._get_liked_movie_idxs(user_id, personal_ratings)
        if not liked_idxs:
            return []

        genre_counts: Dict[str, int] = {}
        for m_idx in liked_idxs:
            for g in self.processor.get_movie_genres(m_idx):
                genre_counts[g] = genre_counts.get(g, 0) + 1

        total = len(liked_idxs)
        return [
            f"You enjoy **{genre}** films ({genre_counts[genre]} liked)"
            for genre in sorted(target_genres)
            if genre_counts.get(genre, 0) / total >= 0.15 or genre_counts.get(genre, 0) >= 2
        ]

    # ------------------------------------------------------------------ #
    # Strategy 3 — Collaborative signal (training-set users only)
    # ------------------------------------------------------------------ #
    def similar_users_liked(
        self,
        user_id: int,
        target_movie_idx: int,
        top_n_users: int = 50,
    ) -> List[str]:
        if user_id not in self.processor.user_map:
            return []

        user_idx        = self.processor.user_map[user_id]
        user_embs       = self._get_user_embeddings()
        target_user_emb = user_embs[user_idx].reshape(1, -1)

        sims            = cosine_similarity(target_user_emb, user_embs)[0]
        sims[user_idx]  = -1
        similar_idxs    = np.argsort(sims)[::-1][:top_n_users]
        similar_ids     = [self.processor.user_map_inv[i] for i in similar_idxs]
        target_movie_id = self.processor.movie_map_inv.get(target_movie_idx)

        if self.processor.ratings_df is None:
            return []

        relevant = self.processor.ratings_df[
            (self.processor.ratings_df["userId"].isin(similar_ids))
            & (self.processor.ratings_df["movieId"] == target_movie_id)
            & (self.processor.ratings_df["rating"] >= 4.0)
        ]
        if len(relevant) >= 1:
            avg  = relevant["rating"].mean()
            n    = len(relevant)
            noun = "utente" if n == 1 else "utenti"
            return [f"**{n}** {noun} con gusti simili lo ha valutato {avg:.1f}/5 ⭐"]
        return []

    # ------------------------------------------------------------------ #
    # Full explanation
    # ------------------------------------------------------------------ #
    def explain(
        self,
        user_id: int,
        target_movie_idx: int,
        personal_ratings: Optional[List[dict]] = None,
        # Fields pre-computed by inference.py — pass them through if available
        similarity_pct: Optional[int] = None,
        confidence: Optional[str] = None,
        mood_tag: Optional[str] = None,
        alternatives: Optional[List[str]] = None,
    ) -> Dict:
        """
        Returns a rich explanation dict:
        {
            "movie":          str,
            "genres":         List[str],
            "similarity_pct": int,          # e.g. 84  → "84% match"
            "confidence":     str,          # "high" / "medium" / "low"
            "mood_tag":       str | None,   # e.g. "Drama"
            "alternatives":   List[str],    # ["Film A", "Film B"]
            "explanations":   List[str],    # human-readable bullet points
        }
        """
        title  = self.processor.get_movie_title(target_movie_idx)
        genres = self.processor.get_movie_genres(target_movie_idx)

        logger.info(f"[EXPLAINER] START — '{title}' for user {user_id}")

        r1 = self.similar_movies_user_liked(user_id, target_movie_idx, personal_ratings=personal_ratings)
        r2 = self.genre_match_explanation(user_id, target_movie_idx, personal_ratings=personal_ratings)
        r3 = self.similar_users_liked(user_id, target_movie_idx)

        reasons = r1 + r2 + r3 or ["This movie matches your overall taste profile."]

        # Prepend similarity badge if available
        if similarity_pct is not None:
            reasons = [f"**{similarity_pct}% match** with your taste"] + reasons

        # Append mood tag if available
        if mood_tag:
            reasons.append(f"You've been watching a lot of **{mood_tag}** lately")

        # Append alternatives if available
        if alternatives:
            alt_str = " or ".join(f"**{a}**" for a in alternatives)
            reasons.append(f"You might also like {alt_str}")

        logger.info(f"[EXPLAINER] COMPLETE — {len(reasons)} reasons for '{title}'")

        return {
            "movie":          title,
            "genres":         genres,
            "similarity_pct": similarity_pct,
            "confidence":     confidence,
            "mood_tag":       mood_tag,
            "alternatives":   alternatives or [],
            "explanations":   reasons,
        }