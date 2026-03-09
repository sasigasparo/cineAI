"""
api/main.py - FastAPI application with authentication + recommendations.
"""
import os
import sys
import json
import logging
import random

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from processor_loader import load_processor_auto
from recommender.model import RecommenderModel
from recommender.inference import Recommender
from recommender.explainability import Explainer
from recommender.dataset import DataProcessor
from api.schemas import (
    RecommendationResponse, RecommendationItem,
    UserHistoryResponse, MovieItem,
    SimilarMoviesResponse, FeedbackRequest, HealthResponse,
)
from auth.database import (
    init_db, create_user, get_user_by_email,
    upsert_user_rating, get_user_ratings,
)
from auth.tokens import create_token, verify_token

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CineAI — Movie Recommender API",
    description="Explainable movie recommendations with user authentication",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

recommender: Recommender = None
explainer:   Explainer   = None
processor:   DataProcessor = None

MODEL_DIR = os.environ.get("MODEL_DIR", "models/")
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"


@app.on_event("startup")
async def startup():
    init_db()

    config_path = os.path.join(MODEL_DIR, "config.json")
    model_path  = os.path.join(MODEL_DIR, "best_model.pth")
    proc_path   = os.path.join(MODEL_DIR, "processor.pkl")

    if not all(os.path.exists(p) for p in [config_path, model_path, proc_path]):
        logger.warning("Model files not found — run train.py first")
        return

    global recommender, explainer, processor

    processor = load_processor_auto(MODEL_DIR)

    # Percorso CSV: un livello sopra la cartella api/
    base     = os.path.dirname(os.path.dirname(__file__))
    ratings_path = os.path.join(base, "data", "ratings.csv")
    movies_path  = os.path.join(base, "data", "movies.csv")

    try:
        logger.info(f"[STARTUP] Loading movies from: {os.path.abspath(movies_path)}")
        logger.info(f"[STARTUP] Loading ratings from: {os.path.abspath(ratings_path)}")

        try:
            movies_df = pd.read_csv(movies_path, dtype={"movieId": int}, encoding="utf-8")
        except UnicodeDecodeError:
            movies_df = pd.read_csv(movies_path, dtype={"movieId": int}, encoding="latin-1")

        ratings_df = pd.read_csv(ratings_path, dtype={"movieId": int, "userId": int})
        ratings_df["movie_idx"] = ratings_df["movieId"].map(processor.movie_map)

        processor.attach_dataframes(ratings_df, movies_df)
        logger.info(f"[STARTUP] ✓ {len(ratings_df)} ratings, {len(movies_df)} movies loaded")

    except FileNotFoundError as e:
        logger.warning(f"[STARTUP] CSV not found: {e}")
    except Exception as e:
        logger.error(f"[STARTUP] Error loading DataFrames: {e}", exc_info=True)

    with open(config_path) as f:
        cfg = json.load(f)

    model = RecommenderModel(
        num_users=cfg["num_users"], num_movies=cfg["num_movies"],
        embedding_dim=cfg["embedding_dim"], hidden_dims=cfg["hidden_dims"],
    )
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    recommender = Recommender(model, processor, device=DEVICE)
    explainer   = Explainer(model, processor, device=DEVICE)
    logger.info(f"[STARTUP] ✓ Model ready — {cfg['num_users']} users, {cfg['num_movies']} movies")


# ── Helpers ───────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class RateMovieRequest(BaseModel):
    movie_id: int
    rating: float  # 0.5 – 5.0

def _assign_movielens_id() -> int:
    """
    Assegna un nuovo MovieLens ID che non è presente nel dataset di training.
    Questo permette di fare collaborative filtering anche per nuovi utenti.
    """
    if processor is None:
        # Se il processor non è ancora caricato, usa un ID alto
        fallback_id = 10000 + random.randint(1, 1000)
        logger.warning(f"[ASSIGN_ID] Processor not loaded, using fallback ID: {fallback_id}")
        return fallback_id
    
    # Trova il massimo ID esistente nel dataset di training
    max_training_id = max(processor.user_map.keys()) if processor.user_map else 0
    logger.debug(f"[ASSIGN_ID] Max training set ID: {max_training_id}")
    
    # Inizia da un ID più alto di quello massimo nel training set
    base_new_id = max_training_id + 1
    
    # Controlla se questo ID è già stato assegnato ad altri utenti nel database
    from auth.database import get_conn
    with get_conn() as conn:
        existing_ids = set(row[0] for row in conn.execute("SELECT movielens_id FROM users WHERE movielens_id IS NOT NULL").fetchall())
    
    logger.debug(f"[ASSIGN_ID] Already assigned IDs in DB: {len(existing_ids)} users")
    
    # Trova il primo ID disponibile
    new_id = base_new_id
    attempts = 0
    while new_id in existing_ids:
        new_id += 1
        attempts += 1
    
    logger.info(f"[ASSIGN_ID] ✓ Assigned MovieLens ID: {new_id} (base: {base_new_id}, collisions: {attempts})")
    return new_id

def _get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")
    token = authorization.split(" ", 1)[1]
    payload = verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Token expired or invalid")
    return payload

def _check_model():
    if recommender is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")


# ── Auth ──────────────────────────────────────────────────────────────
@app.post("/auth/register", status_code=201)
def register(req: RegisterRequest):
    email = req.email.strip().lower()
    logger.info(f"[REGISTER] START - Email: {email}")
    
    # Validazione email
    if not email or "@" not in email:
        logger.warning(f"[REGISTER] ✗ Invalid email format: {email}")
        raise HTTPException(status_code=422, detail="Invalid email address")
    logger.debug(f"[REGISTER]   ✓ Email format valid")
    
    # Validazione password
    if len(req.password) < 6:
        logger.warning(f"[REGISTER] ✗ Password too short (got {len(req.password)} chars, min 6)")
        raise HTTPException(status_code=422, detail="Password must be at least 6 characters")
    logger.debug(f"[REGISTER]   ✓ Password length valid ({len(req.password)} chars)")
    
    # Assegnazione MovieLens ID
    movielens_id = _assign_movielens_id()
    logger.debug(f"[REGISTER]   → Assigned MovieLens ID: {movielens_id}")
    
    # Creazione utente
    try:
        user = create_user(email, req.password, movielens_id)
        logger.info(f"[REGISTER]   ✓ User created in DB - DB ID: {user['id']}")
    except ValueError as e:
        logger.warning(f"[REGISTER] ✗ Email already registered: {email}")
        raise HTTPException(status_code=409, detail="Email already registered")
    
    # Generazione token
    token = create_token(user["id"], user["email"])
    logger.debug(f"[REGISTER]   ✓ JWT token generated (sub={user['id']})")
    
    logger.info(f"[REGISTER] ✓ SUCCESS - Email: {email} | DB ID: {user['id']} | MovieLens ID: {movielens_id}")
    return {"token": token, "user": {"id": user["id"], "email": user["email"], "movielens_id": user["movielens_id"]}}


@app.post("/auth/login")
def login(req: LoginRequest):
    email = req.email.strip().lower()
    user  = get_user_by_email(email)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    from auth.database import verify_password
    if not verify_password(req.password, user["hashed_pw"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token(user["id"], user["email"])
    return {"token": token, "user": {"id": user["id"], "email": user["email"], "movielens_id": user["movielens_id"]}}


@app.get("/auth/me")
def me(current_user: dict = Depends(_get_current_user)):
    from auth.database import get_user_by_id
    user = get_user_by_id(current_user["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": user["id"], "email": user["email"], "movielens_id": user["movielens_id"], "created_at": user["created_at"]}


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if recommender is not None else "model_not_loaded",
        model_loaded=recommender is not None,
        num_users=processor.num_users if processor else 0,
        num_movies=processor.num_movies if processor else 0,
    )

# ── Raccomandazioni ───────────────────────────────────────────────────
@app.get("/recommend", response_model=RecommendationResponse)
def recommend(
    top_k: int = Query(default=10, ge=1, le=50),
    exclude_seen: bool = Query(default=True),
    current_user: dict = Depends(_get_current_user),
):
    _check_model()
    from auth.database import get_user_by_id
    user         = get_user_by_id(current_user["sub"])
    movielens_id = user["movielens_id"]
    user_db_id   = current_user["sub"]

    logger.info(f"[RECOMMEND] User DB={user_db_id}, MovieLens={movielens_id}, email={user['email']}")

    # Leggi sempre i rating personali dal DB
    personal_ratings = get_user_ratings(user_db_id)
    personal_movie_ids = {r["movie_id"] for r in personal_ratings}
    
    if personal_ratings:
        avg_rating = sum(r["rating"] for r in personal_ratings) / len(personal_ratings)
        logger.info(f"[RECOMMEND] ✓ Personal ratings found: {len(personal_ratings)} movies")
        logger.info(f"[RECOMMEND]   Avg rating: {avg_rating:.2f}/5 | Score range: {min(r['rating'] for r in personal_ratings):.1f}-{max(r['rating'] for r in personal_ratings):.1f}")
        
        # Mostra i top 3 film valutati
        top_rated = sorted(personal_ratings, key=lambda x: x["rating"], reverse=True)[:3]
        for i, r in enumerate(top_rated):
            movie_title = processor.get_movie_title(processor.movie_map.get(r["movie_id"], -1)) if r["movie_id"] in processor.movie_map else "Unknown"
            logger.debug(f"[RECOMMEND]   [{i+1}] {movie_title} ({r['rating']}/5)")

    if not personal_ratings:
        raise HTTPException(
            status_code=404,
            detail="No ratings found. Please rate some movies first."
        )

    # Usa SEMPRE content-based filtering basato sui rating personali dell'utente.
    # I nuovi utenti non sono mai nel training set, quindi collaborative filtering
    # non è applicabile — il content-based sui film votati è più accurato.
    logger.info(f"[RECOMMEND] → Using content-based filtering (personalized for {len(personal_ratings)} rated movies)")
    try:
        recs = recommender.recommend(
            user_id=-1,  # forza content-based
            top_k=top_k + len(personal_movie_ids),
            exclude_seen=exclude_seen,
            personal_ratings=personal_ratings,
        )
        logger.info(f"[RECOMMEND] ✓ Content-based algorithm generated {len(recs)} candidates")
    except Exception as e:
        logger.error(f"[RECOMMEND] ✗ Recommendation error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Error generating recommendations")

    # Rimuovi film già valutati dall'utente
    if exclude_seen:
        before = len(recs)
        recs = [r for r in recs if r["movie_id"] not in personal_movie_ids]
        logger.info(f"[RECOMMEND] Filtered seen movies: {before} → {len(recs)} new recommendations")
    else:
        logger.info(f"[RECOMMEND] Keeping all {len(recs)} recommendations (include_seen=True)")

    recs = recs[:top_k]
    logger.info(f"[RECOMMEND] Final list: {len(recs)} recommendations (top_k={top_k})")

    items = []
    for rec in recs:
        exp = explainer.explain(
            user_id=-1,
            target_movie_idx=rec["movie_idx"],
            personal_ratings=personal_ratings,
            similarity_pct=rec.get("similarity_pct"),
            confidence=rec.get("confidence"),
            mood_tag=rec.get("mood_tag"),
            alternatives=rec.get("alternatives", []),
        )
        items.append(RecommendationItem(
            movie_id=rec["movie_id"],
            title=rec["title"],
            genres=rec["genres"],
            score=round(rec["score"], 2),
            explanations=exp["explanations"],
            similarity_pct=exp["similarity_pct"],
            confidence=exp["confidence"],
            mood_tag=exp["mood_tag"],
            alternatives=exp["alternatives"],
        ))


    logger.info(f"[RECOMMEND] ✓ COMPLETE - {len(items)} recommendations generated for user {user_db_id}")
    return RecommendationResponse(
        user_id=user_db_id,
        recommendations=items,
        total=len(items),
    )

# ── Cronologia personale ──────────────────────────────────────────────
@app.get("/user/history", response_model=UserHistoryResponse)
def user_history(
    top_n: int = Query(default=20, ge=1, le=100),
    current_user: dict = Depends(_get_current_user),
):
    """
    Restituisce i film aggiunti personalmente dall'utente (tabella user_ratings),
    NON quelli del dataset MovieLens originale.
    """
    _check_model()
    from auth.database import get_user_by_id

    user    = get_user_by_id(current_user["sub"])
    user_db_id = current_user["sub"]

    # Legge dalla tabella user_ratings del DB
    personal_ratings = get_user_ratings(user_db_id)

    if not personal_ratings:
        return UserHistoryResponse(user_id=user["id"], history=[])

    items = []
    for r in personal_ratings[:top_n]:
        movie_id = r["movie_id"]
        if movie_id not in processor.movie_map:
            continue
        m_idx  = processor.movie_map[movie_id]
        title  = processor.get_movie_title(m_idx)
        genres = processor.get_movie_genres(m_idx)
        items.append(MovieItem(
            movie_id=movie_id,
            title=title,
            genres=genres,
            rating=r["rating"],
        ))

    return UserHistoryResponse(user_id=user["id"], history=items)


# ── Cerca film ────────────────────────────────────────────────────────
@app.get("/search-movies")
def search_movies(
    q: Optional[str] = Query(default=None),
    genre: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    current_user: dict = Depends(_get_current_user),
):
    _check_model()
    if processor._movies_df is None:
        raise HTTPException(status_code=503, detail="Movies data not loaded.")

    df = processor._movies_df.copy()
    if q:
        df = df[df["title"].str.contains(q, case=False, na=False)]
    if genre:
        df = df[df["genres"].str.contains(genre, case=False, na=False)]
    if df.empty:
        return {"results": []}

    df = df.head(limit)
    results = []
    for _, row in df.iterrows():
        movie_id = int(row["movieId"])
        genres   = row["genres"].split("|") if pd.notna(row["genres"]) else []
        results.append({"movie_id": movie_id, "title": row["title"], "genres": genres})
    return {"results": results}


# ── Aggiungi / aggiorna rating personale ─────────────────────────────
@app.post("/user/rate")
def rate_movie(
    req: RateMovieRequest,
    current_user: dict = Depends(_get_current_user),
):
    """
    Salva il rating nel DB (tabella user_ratings).
    Persiste tra i riavvii del server.
    """
    _check_model()

    if req.movie_id not in processor.movie_map:
        raise HTTPException(status_code=404, detail=f"Movie {req.movie_id} not found.")
    if not (0.5 <= req.rating <= 5.0):
        raise HTTPException(status_code=422, detail="Rating must be between 0.5 and 5.0")

    user_db_id = current_user["sub"]
    status = upsert_user_rating(user_db_id, req.movie_id, req.rating)

    logger.info(f"[RATE] {status}: user_db={user_db_id} movie={req.movie_id} rating={req.rating}")
    return {"status": status, "movie_id": req.movie_id, "rating": req.rating}


# ── Film simili ───────────────────────────────────────────────────────
@app.get("/similar-movies/{movie_id}", response_model=SimilarMoviesResponse)
def similar_movies(
    movie_id: int,
    top_k: int = Query(default=5, ge=1, le=20),
    current_user: dict = Depends(_get_current_user),
):
    _check_model()
    if movie_id not in processor.movie_map:
        raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found.")

    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    target_idx = processor.movie_map[movie_id]
    embs       = recommender.get_all_movie_embeddings()
    sims       = cosine_similarity(embs[target_idx].reshape(1, -1), embs)[0]
    sims[target_idx] = -1
    top_idxs   = np.argsort(sims)[::-1][:top_k]

    similar = [MovieItem(
        movie_id=int(processor.movie_map_inv[i]),
        title=processor.get_movie_title(i),
        genres=processor.get_movie_genres(i),
        score=round(float(sims[i]), 3),
    ) for i in top_idxs]

    return SimilarMoviesResponse(
        movie_id=movie_id,
        title=processor.get_movie_title(target_idx),
        similar_movies=similar,
    )


# ── Feedback ──────────────────────────────────────────────────────────
@app.post("/feedback", status_code=204)
def feedback(req: FeedbackRequest, current_user: dict = Depends(_get_current_user)):
    logger.info(f"Feedback uid={current_user['sub']} movie={req.movie_id} helpful={req.helpful}")
    return None