# cineAI
A production-ready movie recommendation system that combines Neural Collaborative Filtering with a three-strategy Explainable AI engine. Every recommendation comes with human-readable reasons, a similarity score, and alternative suggestions — because a black box is not good enough.
# 🎬 Movie Recommender — Explainable AI

A production-ready movie recommendation system built with **Neural Collaborative Filtering** and **explainable AI**. The model not only suggests films, but tells users *why* each movie was recommended.

```
Dataset → Preprocessing → NCF Model → FastAPI → Streamlit
                                    ↓
                              Explainability
                         (similarity + genres + collaborative)
```

---

## ✨ Features

- **Neural Collaborative Filtering** — GMF + MLP fusion (outperforms plain matrix factorization)
- **Explainable recommendations** — three strategies: similar movies you liked, genre matching, collaborative signal
- **REST API** with FastAPI — `/recommend`, `/similar-movies`, `/feedback` endpoints
- **Interactive UI** with Streamlit — ratings history, real-time feedback
- **One-command deployment** with Docker Compose

---

## 🗂 Project Structure

```
movie-recommender-explainable/
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── generate_sample_data.py
├── recommender/
│   ├── dataset.py          # Data loading, preprocessing, encoding
│   ├── model.py            # NCF model (GMF + MLP)
│   ├── trainer.py          # Training loop, RMSE metrics
│   ├── inference.py        # Top-K recommendation generation
│   └── explainability.py   # Three-strategy explanation engine
├── api/
│   ├── main.py             # FastAPI app
│   └── schemas.py          # Pydantic models
├── frontend/
│   └── app.py              # Streamlit UI
├── tests/
│   ├── test_dataset.py
│   └── test_model.py
├── train.py                # Training entry point
├── Makefile                # Convenient commands
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
└── requirements.txt
```

---

## 🚀 Quickstart

### Option A — Local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample data (or place real MovieLens CSVs in data/)
make data

# 3. Train the model
make train

# 4. Start the API
make api          # → http://localhost:8000/docs

# 5. Start the UI (in a separate terminal)
make frontend     # → http://localhost:8501
```

### Option B — Docker (recommended)

```bash
# 1. Train (runs inside Docker, saves model to ./models/)
make docker-train

# 2. Start API + Frontend
make docker-up    # → UI at http://localhost:8501
                  # → API at http://localhost:8000/docs

# Stop everything
make docker-down
```

---

## 🧠 Model Architecture

```
User ID ──► UserEmbedding (64d) ──► GMF path: element-wise product ──┐
                                                                       ├──► Linear ──► score
Movie ID ─► MovieEmbedding (64d) ──► MLP path: [256→128→64] ─────────┘
```

The **GMF (Generalized Matrix Factorization)** path captures linear user-item interactions. The **MLP path** captures non-linear patterns. Both are fused in a final linear layer.

---

## 💡 Explainability

For every recommendation, three signals are combined:

| Strategy | Example output |
|---|---|
| Similar movies you liked | "You liked **The Matrix**" |
| Genre preference | "You enjoy **Sci-Fi** films (12 liked)" |
| Collaborative filtering | "**8** users with similar taste rated it 4.5/5 ⭐" |

---

## 📡 API Reference

```
GET  /health                     → system status
GET  /recommend/{user_id}        → top-K recommendations + explanations
GET  /user/{user_id}/history     → user's rating history
GET  /similar-movies/{movie_id}  → embedding-based similar films
POST /feedback                   → submit helpful/not-helpful signal
```

Interactive docs available at `http://localhost:8000/docs`.

---

## 📊 Dataset

Uses the [MovieLens](https://grouplens.org/datasets/movielens/) dataset format.
A synthetic sample dataset is included for development.

To use the real dataset:
1. Download `ml-latest-small.zip` from the link above
2. Extract `movies.csv` and `ratings.csv` into `data/`
3. Run `make train`

---

## 🔬 Running Tests

```bash
make test
# or
pytest tests/ -v
```

---

## 🔮 Future Improvements

- **Graph Neural Networks** (LightGCN) for state-of-the-art accuracy
- **MLflow** experiment tracking
- **SHAP values** for feature-level explanation
- Periodic **online retraining** from feedback data
- User cold-start handling via content-based fallback
