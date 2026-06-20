"""
Collaborative-filtering recommender: biased matrix factorization trained
with stochastic gradient descent (the "SVD" approach popularized by the
Netflix Prize).

Prediction:
    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

Trained by minimizing regularized squared error:
    sum (r - r_hat)^2 + reg * (||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2)

This is implemented from scratch with NumPy so there are no tricky native
dependencies (e.g. scikit-surprise) to install.

Cold start note: this model can ONLY score (user, item) pairs seen during
training. Unknown users or items return `None`, which is the signal the
hybrid layer uses to fall back to content-based / popularity scoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MatrixFactorizationCF:
    def __init__(self, n_factors: int = 50, n_epochs: int = 20,
                 lr: float = 0.005, reg: float = 0.02, seed: int = 42,
                 verbose: bool = True):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.seed = seed
        self.verbose = verbose

        self.mu = 0.0
        self.b_u = None
        self.b_i = None
        self.P = None
        self.Q = None
        self.user_map: dict[int, int] = {}
        self.item_map: dict[int, int] = {}

    def fit(self, ratings: pd.DataFrame) -> "MatrixFactorizationCF":
        rng = np.random.default_rng(self.seed)

        users = ratings["userId"].unique()
        items = ratings["movieId"].unique()
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {m: i for i, m in enumerate(items)}

        n_users, n_items = len(users), len(items)
        self.mu = float(ratings["rating"].mean())
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors))

        u_idx = ratings["userId"].map(self.user_map).to_numpy()
        i_idx = ratings["movieId"].map(self.item_map).to_numpy()
        r = ratings["rating"].to_numpy(dtype=float)
        n = len(r)

        for epoch in range(self.n_epochs):
            order = rng.permutation(n)
            sq_err = 0.0
            for idx in order:
                u, i, rui = u_idx[idx], i_idx[idx], r[idx]
                pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
                err = rui - pred
                sq_err += err * err

                self.b_u[u] += self.lr * (err - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (err - self.reg * self.b_i[i])
                pu, qi = self.P[u].copy(), self.Q[i]
                self.P[u] += self.lr * (err * qi - self.reg * pu)
                self.Q[i] += self.lr * (err * pu - self.reg * qi)

            if self.verbose:
                rmse = np.sqrt(sq_err / n)
                print(f"[cf] epoch {epoch + 1:2d}/{self.n_epochs}  train RMSE={rmse:.4f}")
        return self

    def knows_user(self, user_id: int) -> bool:
        return user_id in self.user_map

    def knows_item(self, item_id: int) -> bool:
        return item_id in self.item_map

    def predict(self, user_id: int, item_id: int) -> float | None:
        """Predicted rating, or None if user or item is unknown (cold start)."""
        u = self.user_map.get(user_id)
        i = self.item_map.get(item_id)
        if u is None or i is None:
            return None
        pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
        return float(np.clip(pred, 0.5, 5.0))

    def recommend(self, user_id: int, candidate_item_ids, top_n: int = 10) -> pd.Series:
        """Score candidate items for a known user; returns Series indexed by movieId."""
        u = self.user_map.get(user_id)
        if u is None:
            return pd.Series(dtype=float)
        scores = {}
        for mid in candidate_item_ids:
            i = self.item_map.get(int(mid))
            if i is not None:
                scores[int(mid)] = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
        s = pd.Series(scores)
        return s.sort_values(ascending=False).head(top_n)
