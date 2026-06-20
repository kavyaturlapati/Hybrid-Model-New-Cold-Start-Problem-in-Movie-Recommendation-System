"""
Hybrid recommender that combines collaborative filtering (CF) and
content-based (CB) scoring, with explicit handling for the cold-start problem.

The key idea is an ADAPTIVE blending weight `alpha` that depends on how much
we know about the user:

    alpha = n_user_ratings / (n_user_ratings + K)
    final_score = alpha * cf_score + (1 - alpha) * cb_score

Interpretation:
  * New user (0 ratings)      -> alpha = 0  -> pure content + popularity.
  * Few ratings               -> small alpha -> mostly content, some CF.
  * Experienced user          -> alpha -> 1 -> mostly CF.

Item cold start is handled separately: if a candidate movie was never seen
during CF training, CF cannot score it, so we use its content score only.

Pure cold start (no ratings AND no stated preferences) falls back to a
popularity ranking (a damped/Bayesian average that balances rating and count).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .content_based import ContentBasedRecommender
from .collaborative import MatrixFactorizationCF


def _minmax(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-9:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


class HybridRecommender:
    def __init__(self, cold_start_k: int = 10):
        """
        cold_start_k: controls how fast we trust CF over content. Larger K =
        stay in "content mode" longer before leaning on collaborative signal.
        """
        self.cold_start_k = cold_start_k
        self.cf = MatrixFactorizationCF()
        self.cb = ContentBasedRecommender()
        self.movies: pd.DataFrame | None = None
        self.ratings: pd.DataFrame | None = None
        self.popularity: pd.Series | None = None

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame,
            cf_verbose: bool = True) -> "HybridRecommender":
        self.ratings = ratings
        self.movies = movies.reset_index(drop=True)
        self.cf.verbose = cf_verbose
        self.cf.fit(ratings)
        self.cb.fit(movies)
        self.popularity = self._compute_popularity(ratings)
        return self

    @staticmethod
    def _compute_popularity(ratings: pd.DataFrame) -> pd.Series:
        """Bayesian (damped) average rating -> robust popularity ranking."""
        grp = ratings.groupby("movieId")["rating"]
        counts = grp.count()
        means = grp.mean()
        global_mean = ratings["rating"].mean()
        m = counts.quantile(0.70)  # prior strength
        bayes = (counts * means + m * global_mean) / (counts + m)
        return bayes.sort_values(ascending=False)

    # ------------------------------------------------------------------ #
    # Recommendation entry points
    # ------------------------------------------------------------------ #
    def recommend_for_known_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        user_ratings = self.ratings[self.ratings.userId == user_id][["movieId", "rating"]]
        return self._recommend(user_id, user_ratings, top_n)

    def recommend_for_new_user(self, user_ratings: pd.DataFrame,
                               top_n: int = 10) -> pd.DataFrame:
        """
        For a brand-new user we pass their freshly-supplied ratings
        (columns [movieId, rating]). The CF model has no factors for them,
        so the hybrid automatically leans on content + popularity.
        """
        return self._recommend(user_id=None, user_ratings=user_ratings, top_n=top_n)

    def recommend_by_genres(self, liked_genres: list[str], top_n: int = 10) -> pd.DataFrame:
        """
        Coldest start: user only tells us a few genres they like. We build a
        synthetic profile from those genres and rank by content similarity,
        tie-broken by popularity.
        """
        pseudo = "|".join(liked_genres)
        profile_vec = self.cb.vectorizer.transform(
            [self.cb._tokenize_genres(pseudo)]
        ).toarray()
        scores = self.cb.score_items(profile_vec)
        pop = _minmax(self.popularity.reindex(scores.index).fillna(0))
        blended = 0.8 * _minmax(scores) + 0.2 * pop
        top = blended.sort_values(ascending=False).head(top_n)
        out = self.movies.set_index("movieId").loc[top.index][["title", "genres"]].copy()
        out["score"] = top.values
        out["strategy"] = "genre-cold-start"
        out.index.name = "movieId"
        return out.reset_index()

    def popular_items(self, top_n: int = 10) -> pd.DataFrame:
        top = self.popularity.head(top_n)
        out = self.movies.set_index("movieId").loc[top.index][["title", "genres"]].copy()
        out["score"] = top.values
        out["strategy"] = "popularity"
        return out.reset_index()

    # ------------------------------------------------------------------ #
    # Core blending logic
    # ------------------------------------------------------------------ #
    def _recommend(self, user_id, user_ratings: pd.DataFrame, top_n: int) -> pd.DataFrame:
        n_ratings = len(user_ratings)

        # Truly cold: no history at all -> popularity.
        if n_ratings == 0:
            return self.popular_items(top_n)

        seen = set(user_ratings["movieId"].astype(int))
        candidates = [m for m in self.movies["movieId"].astype(int) if m not in seen]

        # --- content scores for every candidate ---
        profile = self.cb.build_user_profile(user_ratings)
        cb_scores = self.cb.score_items(profile, candidate_movie_ids=candidates)

        # CF scores (only for known user + known items)
        cf_scores = pd.Series(dtype=float)
        user_has_cf = user_id is not None and self.cf.knows_user(user_id)
        if user_has_cf:
            cf_scores = self.cf.recommend(user_id, candidates, top_n=len(candidates))

        # adaptive trust in CF
        alpha = n_ratings / (n_ratings + self.cold_start_k)
        if cf_scores.empty:
            alpha = 0.0  # no CF signal available -> content only

        cb_n = _minmax(cb_scores)
        cf_n = _minmax(cf_scores) if not cf_scores.empty else pd.Series(dtype=float)

        rows = []
        for mid in candidates:
            cb_v = float(cb_n.get(mid, 0.0))
            has_cf = mid in cf_n.index
            cf_v = float(cf_n.get(mid, 0.0))
            if has_cf:
                final = alpha * cf_v + (1 - alpha) * cb_v
                strat = "hybrid"
            else:
                # CF can't score this pair -> content only
                final = cb_v
                strat = "content (user cold start)" if not user_has_cf \
                    else "content (item cold start)"
            rows.append((mid, final, cf_v if has_cf else np.nan, cb_v, strat))

        df = pd.DataFrame(rows, columns=["movieId", "score", "cf_score", "cb_score", "strategy"])
        df = df.sort_values("score", ascending=False).head(top_n)
        meta = self.movies.set_index("movieId").loc[df.movieId][["title", "genres"]].reset_index()
        out = meta.merge(df, on="movieId")
        out["alpha_cf_weight"] = round(alpha, 3)
        return out
