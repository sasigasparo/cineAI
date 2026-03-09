"""
schemas.py - Pydantic models for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import List, Optional



class RecommendationItem(BaseModel):
    movie_id:       int
    title:          str
    genres:         List[str]
    score:          float
    explanations:   List[str]
    similarity_pct: Optional[int] = None   # e.g. 84  → "84% match"
    confidence:     Optional[str] = None   # "high" / "medium" / "low"
    mood_tag:       Optional[str] = None   # e.g. "Drama"
    alternatives:   List[str]     = []     # ["Film A", "Film B"]


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[RecommendationItem]
    total: int


class MovieItem(BaseModel):
    movie_id: int
    title: str
    genres: List[str]
    rating: Optional[float] = None
    score: Optional[float] = None


class UserHistoryResponse(BaseModel):
    user_id: str
    history: List[MovieItem]


class SimilarMoviesResponse(BaseModel):
    movie_id: int
    title: str
    similar_movies: List[MovieItem]


class FeedbackRequest(BaseModel):
    user_id: str
    movie_id: int
    helpful: bool
    rating: Optional[float] = Field(None, ge=0.5, le=5.0)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_users: int
    num_movies: int
