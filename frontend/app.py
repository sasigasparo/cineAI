"""
app.py - Streamlit frontend for the Movie Recommender.
Run: streamlit run frontend/app.py
"""
import streamlit as st
import requests
import pandas as pd

API_URL = "http://api:8000"  # Docker service name; use localhost:8000 locally

st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ------------------------------------------------------------------ #
# Custom CSS — topbar + tab fix
# ------------------------------------------------------------------ #
st.markdown("""
<style>
/* ── Make all 4 tabs scrollable/visible on any screen ── */
[data-testid="stTabs"] > div:first-child {
    overflow-x: auto;
    flex-wrap: nowrap !important;
}
button[data-baseweb="tab"] {
    white-space: nowrap;
    min-width: fit-content;
}
/* ── Topbar divider style ── */
.topbar-email { font-weight: 600; font-size: 0.95rem; }
.topbar-meta  { color: #aaa; font-size: 0.78rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
# Auth helpers
# ------------------------------------------------------------------ #
def get_headers():
    token = st.session_state.get("token")
    return {"Authorization": f"Bearer {token}"} if token else {}

def is_logged_in():
    return bool(st.session_state.get("token"))

# ------------------------------------------------------------------ #
# Health check
# ------------------------------------------------------------------ #
try:
    health   = requests.get(f"{API_URL}/health", timeout=3).json()
    api_ok   = health.get("model_loaded", False)
    n_users  = health.get("num_users", 0)
    n_movies = health.get("num_movies", 0)
except Exception:
    api_ok   = False
    n_users  = 0
    n_movies = 0
    health   = {}

# ------------------------------------------------------------------ #
# TOPBAR — always shown at the top of the page
# ------------------------------------------------------------------ #
if is_logged_in():
    user = st.session_state["user"]
    col_logo, col_info, col_status, col_logout = st.columns([2, 4, 2, 1])
    with col_logo:
        st.markdown("## 🎬 CineAI")
    with col_info:
        st.markdown(f"<span class='topbar-email'>👤 {user['email']}</span>", unsafe_allow_html=True)
        st.markdown(f"<span class='topbar-meta'>MovieLens ID: {user['movielens_id']} &nbsp;·&nbsp; {n_users} users · {n_movies} movies</span>", unsafe_allow_html=True)
    with col_status:
        if api_ok:
            st.success("Model online ✓")
        else:
            st.warning("Model not loaded")
    with col_logout:
        st.write("")  # spacer
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()
else:
    col_logo, _, col_status = st.columns([3, 5, 2])
    with col_logo:
        st.markdown("## 🎬 CineAI")
    with col_status:
        if api_ok:
            st.success("API online ✓")
        else:
            st.error("API offline ✗")

st.divider()

# ------------------------------------------------------------------ #
# NOT LOGGED IN → centered login/register form
# ------------------------------------------------------------------ #
if not is_logged_in():
    if not api_ok:
        st.error("❌ API is offline. Make sure the backend is running.")
        st.stop()

    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("### Welcome 👋")
        st.markdown("*Sign in or create an account to get started.*")
        st.divider()
        auth_mode      = st.radio("", ["Login", "Register"], horizontal=True, label_visibility="collapsed")
        email_input    = st.text_input("Email", placeholder="you@example.com")
        password_input = st.text_input("Password", type="password", placeholder="Min. 6 characters")

        if st.button(auth_mode, use_container_width=True, type="primary"):
            endpoint = "/auth/login" if auth_mode == "Login" else "/auth/register"
            try:
                r = requests.post(
                    f"{API_URL}{endpoint}",
                    json={"email": email_input, "password": password_input},
                )
                if r.status_code in (200, 201):
                    data = r.json()
                    st.session_state["token"] = data["token"]
                    st.session_state["user"]  = data["user"]
                    st.rerun()
                else:
                    st.error(r.json().get("detail", "Error"))
            except Exception as e:
                st.error(f"Connection error: {e}")
    st.stop()

# ------------------------------------------------------------------ #
# Sidebar — recommendation controls (only when logged in)
# ------------------------------------------------------------------ #
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.divider()
    top_k        = st.slider("Recommendations to show", 3, 20, 8)
    exclude_seen = st.checkbox("Exclude already-seen movies", value=True)
    get_recs     = st.button("🎯 Get Recommendations", use_container_width=True, type="primary")

# ------------------------------------------------------------------ #
# Main tabs — all 4 always rendered
# ------------------------------------------------------------------ #
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Recommendations",
    "📖 My History",
    "🔍 Similar Movies",
    "➕ Search & Add Films",
])

# ── Tab 1: Recommendations ───────────────────────────────────────────
with tab1:
    if get_recs:
        with st.spinner("Finding the best movies for you..."):
            resp = requests.get(
                f"{API_URL}/recommend",
                params={"top_k": top_k, "exclude_seen": exclude_seen},
                headers=get_headers(),
            )
        if resp.status_code == 200:
            data = resp.json()
            st.subheader(f"Top {data['total']} recommendations for you")
            for i, rec in enumerate(data["recommendations"], 1):
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"### {i}. {rec['title']}")
                        st.caption(" · ".join(rec["genres"]))
                        st.markdown("**Why we recommend this:**")
                        for exp in rec["explanations"]:
                            st.markdown(f"- {exp}")
                    with col2:
                        score = rec["score"]
                        st.metric("Predicted Rating", f"{score:.1f} / 5.0")
                        st.write("⭐" * int(round(score)))
                        col_yes, col_no = st.columns(2)
                        with col_yes:
                            if st.button("👍", key=f"yes_{i}"):
                                requests.post(
                                    f"{API_URL}/feedback",
                                    json={"user_id": data["user_id"], "movie_id": rec["movie_id"], "helpful": True},
                                    headers=get_headers(),
                                )
                                st.toast("Thanks for the feedback!")
                        with col_no:
                            if st.button("👎", key=f"no_{i}"):
                                requests.post(
                                    f"{API_URL}/feedback",
                                    json={"user_id": data["user_id"], "movie_id": rec["movie_id"], "helpful": False},
                                    headers=get_headers(),
                                )
                                st.toast("Got it, we'll improve!")
                    st.divider()
        elif resp.status_code == 404:
            st.info("📭 No movie data yet. Go to **➕ Search & Add Films** to rate some movies first!")
        else:
            st.error(f"Error: {resp.json().get('detail', 'Unknown error')}")
    else:
        st.info("👈 Click **🎯 Get Recommendations** in the sidebar to start")

# ── Tab 2: User History ──────────────────────────────────────────────
with tab2:
    st.subheader("📖 Your rating history")
    if st.button("Load my history", use_container_width=False):
        resp = requests.get(
            f"{API_URL}/user/history",
            params={"top_n": 20},
            headers=get_headers(),
        )
        if resp.status_code == 200:
            history = resp.json()["history"]
            if history:
                df = pd.DataFrame([
                    {
                        "Title":  h["title"],
                        "Genres": " · ".join(h["genres"]),
                        "Rating": h["rating"],
                    }
                    for h in history
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No ratings found yet. Add some films in **➕ Search & Add Films**!")
        else:
            st.error("Could not load history.")

# ── Tab 3: Similar Movies ────────────────────────────────────────────
with tab3:
    st.subheader("🔍 Find similar movies")
    st.caption("Enter a movie ID to find films with a similar profile in the model.")
    movie_id_input = st.number_input(
        "Movie ID",
        min_value=1,
        value=2571,
        step=1,
        help="Try 2571 (The Matrix), 68954 (Inception), 318 (Shawshank Redemption)",
    )
    if st.button("Find Similar Movies", use_container_width=False):
        resp = requests.get(
            f"{API_URL}/similar-movies/{movie_id_input}",
            params={"top_k": 8},
            headers=get_headers(),
        )
        if resp.status_code == 200:
            data = resp.json()
            st.subheader(f"Movies similar to **{data['title']}**")
            for m in data["similar_movies"]:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"**{m['title']}**")
                    st.caption(" · ".join(m["genres"]))
                with col2:
                    st.write(f"Similarity: `{m['score']:.2f}`")
                st.divider()
        else:
            st.error(f"Movie ID {movie_id_input} not found in the dataset.")

# ── Tab 4: Search & Add Films ─────────────────────────────────────────
with tab4:
    st.subheader("➕ Search & Add Films to your profile")
    st.caption("Search by title or genre, assign a rating, and add it to your profile to improve recommendations.")

    col_search, col_genre = st.columns([3, 1])
    with col_search:
        query = st.text_input(
            "Search by title",
            placeholder="e.g. Matrix, Godfather, Inception…",
            key="search_query",
        )
    with col_genre:
        genre_filter = st.selectbox(
            "Filter by genre",
            [
                "All", "Action", "Adventure", "Animation", "Children",
                "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
                "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
                "Sci-Fi", "Thriller", "War", "Western",
            ],
            key="genre_filter",
        )

    search_clicked = st.button("🔍 Search", type="primary", key="do_search")

    if search_clicked:
        if not query and genre_filter == "All":
            st.warning("Enter a title or select a genre to search.")
        else:
            params = {}
            if query:
                params["q"] = query
            if genre_filter != "All":
                params["genre"] = genre_filter

            with st.spinner("Searching…"):
                resp = requests.get(
                    f"{API_URL}/search-movies",
                    params=params,
                    headers=get_headers(),
                )

            if resp.status_code == 200:
                results = resp.json()["results"]
                if not results:
                    st.warning("No movies found. Try a different title or genre.")
                else:
                    st.success(f"Found **{len(results)}** movies")
                    st.divider()

                    for movie in results:
                        with st.container():
                            c1, c2, c3 = st.columns([3, 2, 2])
                            with c1:
                                st.markdown(f"**{movie['title']}**")
                                genres_str = " · ".join(movie["genres"]) if movie["genres"] else "—"
                                st.caption(genres_str)
                                st.caption(f"ID: `{movie['movie_id']}`")
                            with c2:
                                rating_val = st.select_slider(
                                    "Your rating",
                                    options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                                    value=4.0,
                                    key=f"rating_{movie['movie_id']}",
                                )
                                st.caption("⭐" * int(rating_val))
                            with c3:
                                st.write("")
                                if st.button(
                                    "➕ Add to my profile",
                                    key=f"add_{movie['movie_id']}",
                                    use_container_width=True,
                                ):
                                    add_resp = requests.post(
                                        f"{API_URL}/user/rate",
                                        json={
                                            "movie_id": movie["movie_id"],
                                            "rating":   rating_val,
                                        },
                                        headers=get_headers(),
                                    )
                                    if add_resp.status_code == 200:
                                        status = add_resp.json().get("status")
                                        if status == "updated":
                                            st.toast(f"🔄 Updated **{movie['title']}** → {rating_val}/5")
                                        else:
                                            st.toast(f"✅ Added **{movie['title']}** ({rating_val}/5)!")
                                    else:
                                        detail = add_resp.json().get("detail", "Unknown error")
                                        st.toast(f"❌ {detail}")
                            st.divider()
            else:
                detail = resp.json().get("detail", "Unknown error")
                st.error(f"Search error: {detail}")
    else:
        st.info("Enter a film title or pick a genre above, then click **🔍 Search**.")
