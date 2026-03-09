"""
inference.py - Generate top-K recommendations for a given user.

Content-based filtering:
  1. Weighted average of embeddings by rating
  2. Genre pre-filter on candidates
  3. Popularity boost (85% similarity + 15% log-popularity)
  4. Rich metadata per result:
       - similarity_pct  : % match vs most similar liked movie
       - confidence      : "high" / "medium" / "low" based on final score
       - mood_tag        : dominant genre from last 3 rated movies
       - alternatives    : 2 similar films from the dataset (not already recommended)
"""

import torch
import numpy as np
import logging
from typing import List, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity

from recommender.model import RecommenderModel
from recommender.dataset import DataProcessor

logger = logging.getLogger(__name__)


class Recommender:

    def __init__(
        self,
        model: RecommenderModel,
        processor: DataProcessor,
        device: Optional[str] = None,
    ):
        self.model = model
        self.processor = processor
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.model.eval()

        self.movie_id_to_idx = {
            v: k for k, v in self.processor.movie_map_inv.items()
        }
        self._popularity: Optional[Dict[int, float]] = None

    # ------------------------------------------------------------------ #
    # Popularity
    # ------------------------------------------------------------------ #
    def _get_popularity(self) -> Dict[int, float]:
        if self._popularity is not None:
            return self._popularity
        if self.processor.ratings_df is None:
            self._popularity = {}
            return self._popularity
        counts  = self.processor.ratings_df.groupby("movie_idx").size()
        max_log = np.log1p(counts.max()) if len(counts) > 0 else 1.0
        self._popularity = {
            int(idx): float(np.log1p(cnt) / max_log)
            for idx, cnt in counts.items()
        }
        return self._popularity

    # ------------------------------------------------------------------ #
    # Confidence label
    # ------------------------------------------------------------------ #
    @staticmethod
    def _confidence(score: float) -> str:
        """score is the raw final_score (0-1 range before ×5)."""
        if score >= 0.72:
            return "high"
        if score >= 0.55:
            return "medium"
        return "low"

    # ------------------------------------------------------------------ #
    # Mood tag — dominant genre from the last N rated movies
    # ------------------------------------------------------------------ #
    def _mood_tag(
        self,
        personal_ratings: List[Dict],
        last_n: int = 3,
    ) -> Optional[str]:
        """
        Returns the most frequent genre among the last `last_n` rated movies,
        or None if not determinable.
        """
        # Take the most recent N ratings (assume list is append-ordered)
        recent = personal_ratings[-last_n:]
        genre_counts: Dict[str, int] = {}
        for r in recent:
            mid = r.get("movie_id")
            if mid and mid in self.movie_id_to_idx:
                m_idx = self.movie_id_to_idx[mid]
                for g in self.processor.get_movie_genres(m_idx):
                    genre_counts[g] = genre_counts.get(g, 0) + 1
        if not genre_counts:
            return None
        return max(genre_counts, key=genre_counts.get)

    # ------------------------------------------------------------------ #
    # Alternatives — top-2 similar films NOT already in recommended set
    # ------------------------------------------------------------------ #
    def _find_alternatives(
        self,
        rec_embedding: np.ndarray,
        all_candidate_embeddings: np.ndarray,
        all_candidate_idxs: List[int],
        exclude_idxs: set,
        top_n: int = 2,
    ) -> List[str]:
        sims = cosine_similarity([rec_embedding], all_candidate_embeddings)[0]
        # Exclude already-recommended movies and the movie itself
        for i, m_idx in enumerate(all_candidate_idxs):
            if m_idx in exclude_idxs:
                sims[i] = -1.0
        top = np.argsort(sims)[::-1][:top_n]
        return [
            self.processor.get_movie_title(all_candidate_idxs[i])
            for i in top
            if sims[i] > 0
        ]

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
        personal_ratings: Optional[List[Dict]] = None,
    ) -> List[Dict]:

        in_training  = user_id in self.processor.user_map
        has_personal = bool(personal_ratings)

        if in_training and not has_personal:
            logger.info("[Recommender] Collaborative filtering")
            return self._recommend_collaborative(user_id, top_k, exclude_seen)

        if has_personal:
            logger.info("[Recommender] Content-based filtering")
            return self._recommend_content_based(personal_ratings, top_k, exclude_seen)

        raise ValueError(
            f"User {user_id} not in training data and no personal ratings provided"
        )

    # ------------------------------------------------------------------ #
    # COLLABORATIVE FILTERING
    # ------------------------------------------------------------------ #
    def _recommend_collaborative(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Dict]:

        user_idx    = self.processor.user_map[user_id]
        seen_movies = set()

        if exclude_seen and self.processor.ratings_df is not None:
            user_ratings = self.processor.ratings_df[
                self.processor.ratings_df["userId"] == user_id
            ]
            seen_movies = set(user_ratings["movie_idx"].dropna().astype(int).values)

        candidate_idxs = [m for m in self.processor.movie_map.values() if m not in seen_movies]
        if not candidate_idxs:
            return []

        user_tensor  = torch.LongTensor([user_idx] * len(candidate_idxs)).to(self.device)
        movie_tensor = torch.LongTensor(candidate_idxs).to(self.device)

        with torch.no_grad():
            scores = self.model(user_tensor, movie_tensor).cpu().numpy()

        scores  = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        top_k   = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        return [
            {
                "movie_idx":      candidate_idxs[i],
                "movie_id":       int(self.processor.movie_map_inv[candidate_idxs[i]]),
                "title":          self.processor.get_movie_title(candidate_idxs[i]),
                "genres":         self.processor.get_movie_genres(candidate_idxs[i]),
                "score":          float(scores[i]) * 5,
                "similarity_pct": None,
                "confidence":     self._confidence(float(scores[i])),
                "mood_tag":       None,
                "alternatives":   [],
                "explanation":    "recommended based on similar users",
            }
            for i in top_idx
        ]

    # ------------------------------------------------------------------ #
    # CONTENT-BASED FILTERING
    # ------------------------------------------------------------------ #
    def _recommend_content_based(
        self,
        personal_ratings: List[Dict],
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Dict]:

        logger.info(f"[Recommender] {len(personal_ratings)} personal ratings")

        # 1. Liked movies (rating >= 3.5, fallback to all)
        liked = [r for r in personal_ratings if r.get("rating", 0) >= 3.5] or personal_ratings

        liked_idxs, liked_ratings = [], []
        for r in liked:
            mid = r.get("movie_id")
            if mid and mid in self.movie_id_to_idx:
                liked_idxs.append(self.movie_id_to_idx[mid])
                liked_ratings.append(float(r.get("rating", 3.5)))

        if not liked_idxs:
            raise ValueError("None of the liked movies are in the dataset")

        # 2. Weighted user embedding
        liked_tensor = torch.LongTensor(liked_idxs).to(self.device)
        with torch.no_grad():
            liked_embeddings = self.model.get_movie_embedding(liked_tensor).cpu().numpy()

        weights        = np.array(liked_ratings)
        weights        = weights / weights.sum()
        user_embedding = np.average(liked_embeddings, axis=0, weights=weights)

        # 3. Mood tag (from last 3 ratings, before filtering)
        mood = self._mood_tag(personal_ratings, last_n=3)
        logger.info(f"[Recommender] Mood tag: {mood}")

        # 4. Genre pre-filter
        preferred_genres = set()
        for m_idx in liked_idxs:
            preferred_genres.update(self.processor.get_movie_genres(m_idx))

        seen = set(liked_idxs) if exclude_seen else set()

        def _shares_genre(m_idx: int) -> bool:
            return bool(preferred_genres & set(self.processor.get_movie_genres(m_idx))) if preferred_genres else True

        candidate_idxs = [
            m for m in self.processor.movie_map.values()
            if m not in seen and _shares_genre(m)
        ]
        if not candidate_idxs:
            logger.warning("[Recommender] Genre filter empty — using all candidates")
            candidate_idxs = [m for m in self.processor.movie_map.values() if m not in seen]

        logger.info(f"[Recommender] Candidates after genre filter: {len(candidate_idxs)}")

        # 5. Embedding similarities
        candidate_tensor = torch.LongTensor(candidate_idxs).to(self.device)
        with torch.no_grad():
            candidate_embeddings = self.model.get_movie_embedding(candidate_tensor).cpu().numpy()

        similarities = cosine_similarity([user_embedding], candidate_embeddings)[0]

        # 6. Popularity boost
        popularity   = self._get_popularity()
        pop_scores   = np.array([popularity.get(m, 0.0) for m in candidate_idxs])
        final_scores = 0.85 * similarities + 0.15 * pop_scores

        # 7. Top-K
        top_k   = min(top_k, len(final_scores))
        top_idx = np.argpartition(final_scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(final_scores[top_idx])[::-1]]

        # 8. Similarity % vs best liked movie
        #    For each recommended film, find the max similarity with any liked movie
        #    and express it as a percentage (0-100), clipped to [0, 100].
        def _sim_pct(rec_emb: np.ndarray) -> int:
            sims = cosine_similarity([rec_emb], liked_embeddings)[0]
            raw  = float(sims.max())
            # cosine similarity range [-1, 1] → map to [0, 100]
            pct  = int(round((raw + 1) / 2 * 100))
            return max(0, min(100, pct))

        # 9. Build results
        recommended_idxs = {candidate_idxs[i] for i in top_idx}

        results = []
        for i in top_idx:
            m_idx   = candidate_idxs[i]
            rec_emb = candidate_embeddings[i]
            score   = float(final_scores[i])

            # Most similar liked movies (for explanation text)
            sims_to_liked = cosine_similarity([rec_emb], liked_embeddings)[0]
            top_matches   = np.argsort(sims_to_liked)[::-1][:2]
            match_titles  = [self.processor.get_movie_title(liked_idxs[j]) for j in top_matches]

            # Alternatives: similar films not already recommended or liked
            alternatives = self._find_alternatives(
                rec_emb,
                candidate_embeddings,
                candidate_idxs,
                exclude_idxs=recommended_idxs | seen,
            )

            results.append({
                "movie_idx":      m_idx,
                "movie_id":       int(self.processor.movie_map_inv[m_idx]),
                "title":          self.processor.get_movie_title(m_idx),
                "genres":         self.processor.get_movie_genres(m_idx),
                "score":          score * 5,
                "similarity_pct": _sim_pct(rec_emb),      # e.g. 84
                "confidence":     self._confidence(score), # "high"/"medium"/"low"
                "mood_tag":       mood,                    # e.g. "Drama"
                "alternatives":   alternatives,            # ["Film A", "Film B"]
                "explanation":    f"because you liked {', '.join(match_titles)}",
            })

        return results

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def get_user_history(self, user_id: int, top_n: int = 5) -> List[Dict]:
        if user_id not in self.processor.user_map:
            return []
        user_ratings = (
            self.processor.ratings_df[self.processor.ratings_df["userId"] == user_id]
            .sort_values("rating", ascending=False)
            .head(top_n)
        )
        return [
            {
                "movie_idx": int(row["movie_idx"]),
                "movie_id":  int(row["movieId"]),
                "title":     self.processor.get_movie_title(int(row["movie_idx"])),
                "genres":    self.processor.get_movie_genres(int(row["movie_idx"])),
                "rating":    float(row["rating"]),
            }
            for _, row in user_ratings.iterrows()
        ]

    def get_all_movie_embeddings(self) -> np.ndarray:
        all_idxs = torch.LongTensor(list(self.processor.movie_map.values())).to(self.device)
        with torch.no_grad():
            return self.model.get_movie_embedding(all_idxs).cpu().numpy()