"""
tests/test_dataset.py - Unit tests for data processing.
"""
import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from recommender.dataset import DataProcessor, MovieLensDataset
import torch


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #
@pytest.fixture
def sample_data_dir(tmp_path):
    """Create minimal CSV files for testing."""
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3],
            "movieId": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 7, 2, 3, 4, 5, 6, 7],
            "rating": [5, 4, 3, 2, 5, 4, 3, 4, 5, 4, 3, 5, 2, 3, 4, 5, 4, 3],
            "timestamp": [1000] * 18,
        }
    )
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4, 5, 6, 7],
            "title": [
                "Movie A", "Movie B", "Movie C",
                "Movie D", "Movie E", "Movie F", "Movie G",
            ],
            "genres": [
                "Action|Sci-Fi", "Action|Drama", "Drama",
                "Sci-Fi|Thriller", "Comedy", "Romance", "Action|Thriller",
            ],
        }
    )
    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    movies.to_csv(tmp_path / "movies.csv", index=False)
    return str(tmp_path)


@pytest.fixture
def processor(sample_data_dir):
    p = DataProcessor(data_dir=sample_data_dir, min_user_ratings=3)
    p.load().preprocess()
    return p


# ------------------------------------------------------------------ #
# Tests
# ------------------------------------------------------------------ #
class TestDataProcessor:
    def test_load(self, sample_data_dir):
        p = DataProcessor(data_dir=sample_data_dir)
        p.load()
        assert p.ratings_df is not None
        assert p.movies_df is not None
        assert len(p.ratings_df) == 18

    def test_preprocess_creates_mappings(self, processor):
        assert len(processor.user_map) > 0
        assert len(processor.movie_map) > 0

    def test_user_movie_idx_in_ratings(self, processor):
        assert "user_idx" in processor.ratings_df.columns
        assert "movie_idx" in processor.ratings_df.columns
        assert processor.ratings_df["user_idx"].notna().all()

    def test_rating_normalization(self, processor):
        assert (processor.ratings_df["rating_norm"] >= 0).all()
        assert (processor.ratings_df["rating_norm"] <= 1).all()

    def test_num_users_movies(self, processor):
        assert processor.num_users > 0
        assert processor.num_movies > 0

    def test_get_movie_title(self, processor):
        # Just check it returns a non-empty string
        m_idx = list(processor.movie_map.values())[0]
        title = processor.get_movie_title(m_idx)
        assert isinstance(title, str)
        assert len(title) > 0

    def test_get_movie_genres(self, processor):
        m_idx = list(processor.movie_map.values())[0]
        genres = processor.get_movie_genres(m_idx)
        assert isinstance(genres, list)

    def test_split_returns_loaders(self, processor):
        train, val, test = processor.split(test_size=0.2, val_size=0.1)
        assert train is not None
        assert val is not None
        assert test is not None


class TestMovieLensDataset:
    def test_len(self):
        ds = MovieLensDataset(
            np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0.8, 0.6, 0.4])
        )
        assert len(ds) == 3

    def test_getitem_types(self):
        ds = MovieLensDataset(
            np.array([0, 1]), np.array([2, 3]), np.array([0.9, 0.7])
        )
        u, m, r = ds[0]
        assert isinstance(u, torch.Tensor)
        assert isinstance(m, torch.Tensor)
        assert isinstance(r, torch.Tensor)
