"""
Data loading utilities.

Loads the MovieLens `ml-latest-small` dataset if it is present in the data
directory, otherwise generates a structured synthetic dataset so the whole
project runs out of the box (even with no internet access).

Returns two pandas DataFrames:
    ratings: columns [userId, movieId, rating]
    movies:  columns [movieId, title, genres]   (genres are pipe-separated)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

GENRE_POOL = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Horror", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]


def _movielens_dir(data_dir: str) -> str | None:
    """Return the ml-latest-small folder if it exists, else None."""
    candidate = os.path.join(data_dir, "ml-latest-small")
    if os.path.isfile(os.path.join(candidate, "ratings.csv")):
        return candidate
    # Also accept files placed directly in data/
    if os.path.isfile(os.path.join(data_dir, "ratings.csv")):
        return data_dir
    return None


def load_movielens(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = _movielens_dir(data_dir)
    if folder is None:
        raise FileNotFoundError("MovieLens data not found")
    ratings = pd.read_csv(os.path.join(folder, "ratings.csv"))
    movies = pd.read_csv(os.path.join(folder, "movies.csv"))
    ratings = ratings[["userId", "movieId", "rating"]].copy()
    movies = movies[["movieId", "title", "genres"]].copy()
    return ratings, movies


def generate_synthetic(
    n_users: int = 600,
    n_movies: int = 500,
    ratings_per_user: int = 90,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a synthetic dataset with strong, *recoverable* structure so that
    both collaborative filtering and content-based methods have real signal:

      * each movie has 1-3 genres,
      * each user has 1-2 strongly preferred genres,
      * users mostly rate movies from their preferred genres (the rest is
        exploration), and the rating reflects genre affinity plus noise.

    This mirrors the qualitative behaviour of MovieLens closely enough for
    the offline demo to produce sensible metrics.
    """
    rng = np.random.default_rng(seed)
    n_genres = len(GENRE_POOL)

    # --- movies: each gets 1-3 genres ---
    movie_genre_idx = []
    movie_rows = []
    genre_to_movies: dict[int, list[int]] = {g: [] for g in range(n_genres)}
    for mid in range(n_movies):
        k = rng.integers(1, 4)
        idx = rng.choice(n_genres, size=k, replace=False)
        movie_genre_idx.append(idx)
        for g in idx:
            genre_to_movies[g].append(mid)
        genres = "|".join(GENRE_POOL[i] for i in idx)
        movie_rows.append({"movieId": mid + 1, "title": f"Synthetic Movie {mid + 1}",
                           "genres": genres})
    movies = pd.DataFrame(movie_rows)

    movie_vecs = np.zeros((n_movies, n_genres))
    for m, idx in enumerate(movie_genre_idx):
        movie_vecs[m, idx] = 1.0
    movie_vecs /= np.linalg.norm(movie_vecs, axis=1, keepdims=True) + 1e-9

    movie_quality = rng.normal(0, 0.5, size=n_movies)  # some movies are just better

    rows = []
    for u in range(n_users):
        # user taste: 1-2 strongly preferred genres
        n_pref = rng.integers(1, 3)
        pref = rng.choice(n_genres, size=n_pref, replace=False)
        taste = np.zeros(n_genres)
        taste[pref] = 1.0
        taste /= np.linalg.norm(taste) + 1e-9
        user_bias = rng.normal(0, 0.3)

        # candidate pool: 70% from preferred genres, 30% exploration
        pref_movies = sorted({m for g in pref for m in genre_to_movies[g]})
        n_pref_draw = int(ratings_per_user * 0.7)
        n_rand_draw = ratings_per_user - n_pref_draw
        chosen = set()
        if pref_movies:
            chosen.update(rng.choice(pref_movies,
                                     size=min(n_pref_draw, len(pref_movies)),
                                     replace=False))
        while len(chosen) < ratings_per_user:
            chosen.add(int(rng.integers(0, n_movies)))

        for m in chosen:
            affinity = float(taste @ movie_vecs[m])         # [0, 1]-ish
            score = 2.6 + 2.4 * affinity + movie_quality[m] + user_bias + rng.normal(0, 0.35)
            score = float(np.clip(round(score * 2) / 2, 0.5, 5.0))
            rows.append({"userId": u + 1, "movieId": m + 1, "rating": score})

    ratings = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return ratings, movies


def load_data(data_dir: str = "data", verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens if available, otherwise synthetic data."""
    try:
        ratings, movies = load_movielens(data_dir)
        if verbose:
            print(f"[data] Loaded MovieLens: {len(ratings):,} ratings, "
                  f"{ratings.userId.nunique():,} users, {len(movies):,} movies.")
        return ratings, movies
    except FileNotFoundError:
        if verbose:
            print("[data] MovieLens not found -> generating synthetic dataset.")
            print("[data] (Run `python scripts/download_data.py` to use real data.)")
        ratings, movies = generate_synthetic()
        if verbose:
            print(f"[data] Synthetic: {len(ratings):,} ratings, "
                  f"{ratings.userId.nunique():,} users, {len(movies):,} movies.")
        return ratings, movies


if __name__ == "__main__":
    r, m = load_data()
    print(r.head())
    print(m.head())
