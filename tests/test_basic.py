"""
Basic smoke tests. Run with:  python -m pytest tests/ -q
(or just `python tests/test_basic.py`)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src.data_loader import generate_synthetic
from src.hybrid import HybridRecommender


def _small_model():
    ratings, movies = generate_synthetic(n_users=120, n_movies=120,
                                         ratings_per_user=40, seed=0)
    model = HybridRecommender(cold_start_k=10).fit(ratings, movies, cf_verbose=False)
    return model, ratings, movies


def test_known_user_recommendations():
    model, ratings, _ = _small_model()
    uid = int(ratings.userId.iloc[0])
    recs = model.recommend_for_known_user(uid, top_n=5)
    assert len(recs) == 5
    assert "score" in recs.columns
    # should not recommend already-seen movies
    seen = set(ratings[ratings.userId == uid].movieId)
    assert not set(recs.movieId) & seen


def test_new_user_is_content_based():
    model, _, movies = _small_model()
    seed = movies.sample(2, random_state=1)[["movieId"]].copy()
    seed["rating"] = 5.0
    recs = model.recommend_for_new_user(seed, top_n=5)
    assert len(recs) == 5
    # no CF profile -> alpha should be 0
    assert (recs["alpha_cf_weight"] == 0.0).all()


def test_genre_cold_start():
    model, _, _ = _small_model()
    recs = model.recommend_by_genres(["Action", "Sci-Fi"], top_n=5)
    assert len(recs) == 5
    assert (recs["strategy"] == "genre-cold-start").all()


def test_popularity_fallback():
    model, _, _ = _small_model()
    recs = model.popular_items(top_n=5)
    assert len(recs) == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("All tests passed ✅")
