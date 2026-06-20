"""
Interactive Streamlit demo for the hybrid cold-start recommender.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import streamlit as st

from src.data_loader import load_data
from src.hybrid import HybridRecommender

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource(show_spinner="Loading data and training the model...")
def get_model():
    ratings, movies = load_data("data", verbose=False)
    model = HybridRecommender(cold_start_k=10).fit(ratings, movies, cf_verbose=False)
    return model, ratings, movies


model, ratings, movies = get_model()
all_genres = sorted({g for gs in movies["genres"] for g in gs.split("|")
                     if g and g != "(no genres listed)"})

st.title("🎬 Hybrid Movie Recommender — with Cold-Start Handling")
st.caption("Content-based + collaborative filtering, with an adaptive blend that "
           "handles brand-new users and brand-new movies.")

mode = st.sidebar.radio(
    "Choose a scenario",
    ["Existing user", "New user (pick movies)", "Cold start (pick genres)", "Most popular"],
)
top_n = st.sidebar.slider("How many recommendations?", 5, 20, 10)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How cold start is handled**\n\n"
    "- *Existing user* → mostly collaborative filtering\n"
    "- *New user* → content-based from the movies they pick\n"
    "- *Genres only* → content similarity to a genre profile\n"
    "- *No info at all* → popularity fallback"
)


def show(df: pd.DataFrame):
    cols = [c for c in ["title", "genres", "score", "cf_score", "cb_score",
                        "strategy", "alpha_cf_weight"] if c in df.columns]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)


if mode == "Existing user":
    uid = st.selectbox("Pick a user id", sorted(ratings["userId"].unique())[:300])
    hist = (ratings[ratings.userId == uid]
            .merge(movies, on="movieId")
            .sort_values("rating", ascending=False))
    with st.expander(f"User {uid}'s rating history ({len(hist)} ratings)"):
        st.dataframe(hist[["title", "genres", "rating"]],
                     use_container_width=True, hide_index=True)
    if st.button("Recommend", type="primary"):
        show(model.recommend_for_known_user(int(uid), top_n=top_n))

elif mode == "New user (pick movies)":
    st.write("Pick a few movies you like (and how much). The model has no learned "
             "profile for you, so it leans on **content-based** signal.")
    picks = st.multiselect("Movies you like", movies["title"].tolist(),
                           max_selections=8)
    rating_val = st.slider("Assume you rated these around", 3.0, 5.0, 4.5, 0.5)
    if st.button("Recommend", type="primary"):
        if not picks:
            st.warning("Pick at least one movie.")
        else:
            seed = movies[movies.title.isin(picks)][["movieId"]].copy()
            seed["rating"] = rating_val
            show(model.recommend_for_new_user(seed, top_n=top_n))

elif mode == "Cold start (pick genres)":
    st.write("The coldest start: we know nothing except a couple of genres you like.")
    liked = st.multiselect("Genres you like", all_genres, default=all_genres[:2])
    if st.button("Recommend", type="primary"):
        if not liked:
            st.warning("Pick at least one genre.")
        else:
            show(model.recommend_by_genres(liked, top_n=top_n))

else:  # Most popular
    st.write("No information at all → fall back to a popularity ranking "
             "(a damped/Bayesian average that balances rating and number of votes).")
    show(model.popular_items(top_n=top_n))
