"""
dataset.py - Data loading and preprocessing for MovieLens dataset.
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict
import os


class MovieLensDataset(Dataset):
    """PyTorch Dataset for MovieLens ratings."""

    def __init__(self, users: np.ndarray, movies: np.ndarray, ratings: np.ndarray):
        self.users = torch.LongTensor(users)
        self.movies = torch.LongTensor(movies)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.users[idx], self.movies[idx], self.ratings[idx]


class DataProcessor:
    """Handles all data loading, cleaning and encoding."""

    def __init__(self, data_dir: str = "data/", min_user_ratings: int = 5):
        self.data_dir = data_dir
        self.min_user_ratings = min_user_ratings
        self.user_map: Dict[int, int] = {}
        self.movie_map: Dict[int, int] = {}
        self.user_map_inv: Dict[int, int] = {}
        self.movie_map_inv: Dict[int, int] = {}
        self.movies_df: pd.DataFrame = None
        self.ratings_df: pd.DataFrame = None

    def load(self) -> "DataProcessor":
        """Load raw CSV files."""
        self.ratings_df = pd.read_csv(os.path.join(self.data_dir, "ratings.csv"))
        self.movies_df = pd.read_csv(
            os.path.join(self.data_dir, "movies.csv"),
            encoding="utf-8",
            encoding_errors="replace",
        )
        # Sanitize titles to avoid JSON serialization errors with special chars
        self.movies_df["title"] = (
            self.movies_df["title"]
            .astype(str)
            .str.encode("ascii", errors="replace")
            .str.decode("ascii")
        )
        print(f"Loaded {len(self.ratings_df)} ratings, {len(self.movies_df)} movies")
        return self

    def preprocess(self) -> "DataProcessor":
        """Clean and encode the dataset."""
        # Remove users with fewer than min_user_ratings interactions
        user_counts = self.ratings_df["userId"].value_counts()
        active_users = user_counts[user_counts >= self.min_user_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df["userId"].isin(active_users)]
        print(f"After filtering: {len(self.ratings_df)} ratings from {len(active_users)} users")

        # Encode user and movie IDs to contiguous integers
        user_ids = self.ratings_df["userId"].unique()
        movie_ids = self.ratings_df["movieId"].unique()

        self.user_map = {uid: i for i, uid in enumerate(user_ids)}
        self.movie_map = {mid: i for i, mid in enumerate(movie_ids)}
        self.user_map_inv = {i: uid for uid, i in self.user_map.items()}
        self.movie_map_inv = {i: mid for mid, i in self.movie_map.items()}

        self.ratings_df["user_idx"] = self.ratings_df["userId"].map(self.user_map)
        self.ratings_df["movie_idx"] = self.ratings_df["movieId"].map(self.movie_map)

        # Normalize ratings to [0, 1]
        self.ratings_df["rating_norm"] = self.ratings_df["rating"] / 5.0

        return self

    def get_genre_matrix(self) -> np.ndarray:
        """Build a (num_movies_in_ratings x num_genres) binary matrix."""
        all_genres = set()
        for genres in self.movies_df["genres"]:
            all_genres.update(genres.split("|"))
        all_genres = sorted(all_genres)
        self.genre_list = all_genres

        # Only include movies that appear in ratings
        rated_movie_ids = set(self.ratings_df["movieId"].unique())
        genre_matrix = np.zeros((len(self.movie_map), len(all_genres)), dtype=np.float32)

        for _, row in self.movies_df.iterrows():
            if row["movieId"] in self.movie_map:
                idx = self.movie_map[row["movieId"]]
                for genre in row["genres"].split("|"):
                    genre_idx = all_genres.index(genre)
                    genre_matrix[idx, genre_idx] = 1.0

        return genre_matrix

    def split(
        self, test_size: float = 0.2, val_size: float = 0.1
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Split into train/val/test DataLoaders."""
        df = self.ratings_df.dropna(subset=["user_idx", "movie_idx"])

        users = df["user_idx"].values
        movies = df["movie_idx"].values
        ratings = df["rating_norm"].values

        # Train / temp split
        u_train, u_temp, m_train, m_temp, r_train, r_temp = train_test_split(
            users, movies, ratings, test_size=(test_size + val_size), random_state=42
        )
        # Val / test split
        relative_val = val_size / (test_size + val_size)
        u_val, u_test, m_val, m_test, r_val, r_test = train_test_split(
            u_temp, m_temp, r_temp, test_size=(1 - relative_val), random_state=42
        )

        train_loader = DataLoader(
            MovieLensDataset(u_train, m_train, r_train), batch_size=256, shuffle=True
        )
        val_loader = DataLoader(
            MovieLensDataset(u_val, m_val, r_val), batch_size=256, shuffle=False
        )
        test_loader = DataLoader(
            MovieLensDataset(u_test, m_test, r_test), batch_size=256, shuffle=False
        )

        print(
            f"Split → train: {len(u_train)}, val: {len(u_val)}, test: {len(u_test)}"
        )
        return train_loader, val_loader, test_loader

    @property
    def num_users(self) -> int:
        return len(self.user_map)

    @property
    def num_movies(self) -> int:
        return len(self.movie_map)

    def get_movie_title(self, movie_idx: int) -> str:
        movie_id = self.movie_map_inv.get(movie_idx)
        if movie_id is None:
            return "Unknown"
        row = self.movies_df[self.movies_df["movieId"] == movie_id]
        return row["title"].values[0] if len(row) else "Unknown"

    def get_movie_genres(self, movie_idx: int) -> list:
        movie_id = self.movie_map_inv.get(movie_idx)
        if movie_id is None:
            return []
        row = self.movies_df[self.movies_df["movieId"] == movie_id]
        if not len(row):
            return []
        return row["genres"].values[0].split("|")
