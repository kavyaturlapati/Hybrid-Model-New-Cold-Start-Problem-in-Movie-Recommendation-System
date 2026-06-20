"""
Content-based recommender.

Represents each movie by a TF-IDF vector over its genres, then builds a
per-user "taste profile" as the rating-weighted average of the movies they
have rated. A movie's content score for a user is the cosine similarity
between the user profile and the movie vector.

Crucially for the COLD-START problem:
  * A brand-new movie still has a content vector (from its genres), so it can
    be recommended even with zero ratings  -> solves item cold start.
  * A new user who supplies even a couple of liked genres / movies gets a
    usable profile immediately -> helps with user cold start.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    def __init__(self):
        self.vectorizer: TfidfVectorizer | None = None
        self.item_matrix = None            # (n_movies, n_features) sparse
        self.movie_ids: np.ndarray | None = None
        self.movieid_to_row: dict[int, int] = {}
        self.movies: pd.DataFrame | None = None

    @staticmethod
    def _tokenize_genres(genres: str) -> str:
        # "Action|Sci-Fi" -> "action sci-fi"  (space-separated tokens)
        if not isinstance(genres, str) or genres in ("", "(no genres listed)"):
            return "unknown"
        return genres.replace("|", " ").replace("-", "").lower()

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        self.movies = movies.reset_index(drop=True)
        corpus = self.movies["genres"].apply(self._tokenize_genres).tolist()
        self.vectorizer = TfidfVectorizer(token_pattern=r"[^ ]+")
        self.item_matrix = self.vectorizer.fit_transform(corpus)
        self.movie_ids = self.movies["movieId"].to_numpy()
        self.movieid_to_row = {mid: i for i, mid in enumerate(self.movie_ids)}
        return self

    def build_user_profile(self, user_ratings: pd.DataFrame) -> np.ndarray:
        """
        user_ratings: DataFrame with columns [movieId, rating].
        Profile = weighted average of item vectors, weights = (rating - 2.5)
        so that disliked movies push the profile away.
        """
        rows, weights = [], []
        for _, r in user_ratings.iterrows():
            row = self.movieid_to_row.get(int(r["movieId"]))
            if row is not None:
                rows.append(row)
                weights.append(float(r["rating"]) - 2.5)
        if not rows:
            # No usable history -> empty profile (caller falls back to popularity)
            return np.zeros((1, self.item_matrix.shape[1]))
        vecs = self.item_matrix[rows].toarray()
        weights = np.array(weights).reshape(-1, 1)
        profile = (vecs * weights).sum(axis=0, keepdims=True)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        return profile

    def score_items(self, profile: np.ndarray, candidate_movie_ids=None) -> pd.Series:
        """Return cosine-similarity scores for candidate movies (or all)."""
        if candidate_movie_ids is None:
            rows = np.arange(len(self.movie_ids))
            ids = self.movie_ids
        else:
            rows, ids = [], []
            for mid in candidate_movie_ids:
                row = self.movieid_to_row.get(int(mid))
                if row is not None:
                    rows.append(row)
                    ids.append(mid)
            rows = np.array(rows, dtype=int)
            ids = np.array(ids)
        sims = cosine_similarity(profile, self.item_matrix[rows]).ravel()
        return pd.Series(sims, index=ids)

    def recommend(self, user_ratings: pd.DataFrame, top_n: int = 10,
                  exclude_seen: bool = True) -> pd.DataFrame:
        profile = self.build_user_profile(user_ratings)
        scores = self.score_items(profile)
        if exclude_seen:
            seen = set(user_ratings["movieId"].astype(int))
            scores = scores[~scores.index.isin(seen)]
        top = scores.sort_values(ascending=False).head(top_n)
        out = self.movies.set_index("movieId").loc[top.index][["title", "genres"]].copy()
        out["content_score"] = top.values
        out.index.name = "movieId"
        return out.reset_index()
