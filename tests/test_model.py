"""
tests/test_model.py - Unit tests for RecommenderModel.
"""
import pytest
import torch
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from recommender.model import RecommenderModel


@pytest.fixture
def model():
    return RecommenderModel(
        num_users=100,
        num_movies=50,
        embedding_dim=32,
        hidden_dims=[64, 32],
        dropout=0.0,  # deterministic for tests
    )


class TestRecommenderModel:
    def test_output_shape(self, model):
        users = torch.LongTensor([0, 1, 2])
        movies = torch.LongTensor([0, 1, 2])
        out = model(users, movies)
        assert out.shape == (3,)

    def test_output_range(self, model):
        users = torch.LongTensor(list(range(50)))
        movies = torch.LongTensor(list(range(50)))
        out = model(users, movies)
        # sigmoid output should be in [0, 1]
        assert (out >= 0).all()
        assert (out <= 1).all()

    def test_user_embedding_shape(self, model):
        users = torch.LongTensor([0, 1, 2])
        emb = model.get_user_embedding(users)
        assert emb.shape == (3, 32)

    def test_movie_embedding_shape(self, model):
        movies = torch.LongTensor([0, 1, 2])
        emb = model.get_movie_embedding(movies)
        assert emb.shape == (3, 32)

    def test_gradients_flow(self, model):
        users = torch.LongTensor([0, 1])
        movies = torch.LongTensor([0, 1])
        out = model(users, movies)
        loss = out.sum()
        loss.backward()
        # Check that user embedding gradient exists
        assert model.user_embedding.weight.grad is not None

    def test_different_users_different_outputs(self, model):
        model.eval()
        movie = torch.LongTensor([0, 0])
        users = torch.LongTensor([0, 1])
        with torch.no_grad():
            out = model(users, movie)
        # Two different users should (almost certainly) give different scores
        assert out[0].item() != out[1].item()
