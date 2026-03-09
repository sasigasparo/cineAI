"""
auth/database.py - SQLite database for user accounts and personal ratings.

Tables:
  users        - account registrati
  user_ratings - rating personali aggiunti dagli utenti (separati dal dataset MovieLens)
"""
import sqlite3
import os
import hashlib
import secrets
import string
import logging
from datetime import datetime
from typing import Optional, List

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("DB_PATH", "data/users.db")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def generate_user_id() -> str:
    """Generate a unique alphanumeric user ID."""
    while True:
        # Generate 8-character alphanumeric ID
        user_id = ''.join(secrets.choice(string.ascii_letters + string.digits) for _ in range(8))
        # Check if it already exists
        with get_conn() as conn:
            existing = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
            if not existing:
                return user_id


def init_db():
    """Create tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id           TEXT PRIMARY KEY,
                email        TEXT UNIQUE NOT NULL,
                hashed_pw    TEXT NOT NULL,
                movielens_id INTEGER,
                created_at   TEXT NOT NULL
            )
        """)
        # Tabella rating personali — separata dal dataset MovieLens
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_ratings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    TEXT NOT NULL,
                movie_id   INTEGER NOT NULL,
                rating     REAL NOT NULL,
                added_at   TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id),
                UNIQUE(user_id, movie_id)
            )
        """)
        conn.commit()
    print(f"Database ready at {DB_PATH}")


# ── Password hashing ──────────────────────────────────────────────────
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{h}"


def verify_password(password: str, hashed: str) -> bool:
    try:
        salt, h = hashed.split(":", 1)
        return hashlib.sha256((salt + password).encode()).hexdigest() == h
    except Exception:
        return False


# ── User CRUD ─────────────────────────────────────────────────────────
def create_user(email: str, password: str, movielens_id: int) -> dict:
    hashed = hash_password(password)
    user_id = generate_user_id()
    logger.debug(f"[DB] Creating user: email={email}, db_id={user_id}, movielens_id={movielens_id}")
    
    with get_conn() as conn:
        try:
            conn.execute(
                "INSERT INTO users (id, email, hashed_pw, movielens_id, created_at) VALUES (?,?,?,?,?)",
                (user_id, email.lower().strip(), hashed, movielens_id, datetime.utcnow().isoformat()),
            )
            conn.commit()
            logger.info(f"[DB] ✓ User inserted: db_id={user_id}, email={email}")
            return get_user_by_email(email)
        except sqlite3.IntegrityError as e:
            logger.warning(f"[DB] ✗ Integrity error creating user {email}: {e}")
            raise ValueError("Email already registered")


def get_user_by_email(email: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.lower().strip(),)
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        return dict(row) if row else None


def count_users() -> int:
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


# ── Personal ratings CRUD ─────────────────────────────────────────────
def upsert_user_rating(user_id: str, movie_id: int, rating: float) -> str:
    """
    Inserisce o aggiorna un rating personale.
    Restituisce 'added' o 'updated'.
    """
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM user_ratings WHERE user_id=? AND movie_id=?",
            (user_id, movie_id)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE user_ratings SET rating=?, added_at=? WHERE user_id=? AND movie_id=?",
                (rating, datetime.utcnow().isoformat(), user_id, movie_id)
            )
            conn.commit()
            return "updated"
        else:
            conn.execute(
                "INSERT INTO user_ratings (user_id, movie_id, rating, added_at) VALUES (?,?,?,?)",
                (user_id, movie_id, rating, datetime.utcnow().isoformat())
            )
            conn.commit()
            return "added"


def get_user_ratings(user_id: str) -> List[dict]:
    """Restituisce tutti i rating personali di un utente, dal più recente."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT movie_id, rating, added_at FROM user_ratings WHERE user_id=? ORDER BY added_at DESC",
            (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def delete_user_rating(user_id: str, movie_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM user_ratings WHERE user_id=? AND movie_id=?",
            (user_id, movie_id)
        )
        conn.commit()
        return cur.rowcount > 0