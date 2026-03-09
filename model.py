"""
model.py - Neural Collaborative Filtering with dot-product + MLP fusion.

Architecture (Two-Tower + MLP):
  User ID ──► UserEmbedding ──┐
                               ├──► dot product ──► scalar
  Movie ID ─► MovieEmbedding ─┘
                               │
                               └──► concat ──► MLP ──► scalar
                                          ──► weighted sum ──► final score
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RecommenderModel(nn.Module):
    """
    Neural Collaborative Filtering:
    - Combines dot-product (GMF path) and deep MLP for expressiveness.
    - Both signals are fused via a learned linear layer.
    """

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 64,
        hidden_dims: list = [256, 128, 64],
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        # --- Embedding layers ---
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)

        # Separate smaller embeddings for GMF path
        self.user_embedding_gmf = nn.Embedding(num_users, embedding_dim // 2)
        self.movie_embedding_gmf = nn.Embedding(num_movies, embedding_dim // 2)

        # --- MLP path ---
        mlp_input_dim = embedding_dim * 2
        layers = []
        for hidden_dim in hidden_dims:
            layers += [
                nn.Linear(mlp_input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            mlp_input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        # --- Fusion layer ---
        # GMF output dim + MLP last hidden dim
        fusion_input = (embedding_dim // 2) + hidden_dims[-1]
        self.fusion = nn.Linear(fusion_input, 1)

        self._init_weights()

    def _init_weights(self):
        for emb in [
            self.user_embedding,
            self.movie_embedding,
            self.user_embedding_gmf,
            self.movie_embedding_gmf,
        ]:
            nn.init.normal_(emb.weight, std=0.01)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(
        self, user: torch.Tensor, movie: torch.Tensor
    ) -> torch.Tensor:
        # MLP path
        u_mlp = self.user_embedding(user)
        m_mlp = self.movie_embedding(movie)
        mlp_out = self.mlp(torch.cat([u_mlp, m_mlp], dim=1))

        # GMF path (element-wise product)
        u_gmf = self.user_embedding_gmf(user)
        m_gmf = self.movie_embedding_gmf(movie)
        gmf_out = u_gmf * m_gmf

        # Fuse and predict
        fused = torch.cat([gmf_out, mlp_out], dim=1)
        out = torch.sigmoid(self.fusion(fused))
        return out.squeeze(1)

    def get_user_embedding(self, user: torch.Tensor) -> torch.Tensor:
        """Return raw user embedding (for explainability)."""
        return self.user_embedding(user)

    def get_movie_embedding(self, movie: torch.Tensor) -> torch.Tensor:
        """Return raw movie embedding (for explainability)."""
        return self.movie_embedding(movie)
