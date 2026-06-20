"""
Evaluation utilities.

Provides:
  * rating-prediction accuracy (RMSE, MAE) for the CF model
  * top-N ranking quality (Precision@K, Recall@K) for the hybrid model
  * a dedicated COLD-START experiment that holds out most of a user's ratings
    and measures how well each strategy does with very little history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .collaborative import MatrixFactorizationCF
from .hybrid import HybridRecommender


def train_test_split_ratings(ratings: pd.DataFrame, test_size: float = 0.2,
                             seed: int = 42):
    return train_test_split(ratings, test_size=test_size, random_state=seed)


def evaluate_cf_rmse(cf: MatrixFactorizationCF, test: pd.DataFrame) -> dict:
    preds, truth = [], []
    for _, row in test.iterrows():
        p = cf.predict(int(row["userId"]), int(row["movieId"]))
        if p is not None:                      # skip unknown (cold) pairs
            preds.append(p)
            truth.append(float(row["rating"]))
    preds, truth = np.array(preds), np.array(truth)
    if len(preds) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "n": 0}
    rmse = float(np.sqrt(np.mean((preds - truth) ** 2)))
    mae = float(np.mean(np.abs(preds - truth)))
    return {"rmse": rmse, "mae": mae, "n": len(preds)}


def precision_recall_at_k(model: HybridRecommender, train: pd.DataFrame,
                          test: pd.DataFrame, k: int = 10,
                          like_threshold: float = 4.0,
                          n_users: int = 100, seed: int = 42) -> dict:
    """
    For a sample of users, recommend top-K from items they had NOT rated in
    train, then check how many appear among their highly-rated test items.
    """
    rng = np.random.default_rng(seed)
    test_likes = test[test.rating >= like_threshold]
    eligible = test_likes["userId"].unique()
    if len(eligible) == 0:
        return {"precision@k": float("nan"), "recall@k": float("nan"), "k": k, "users": 0}
    sample = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)

    precisions, recalls = [], []
    for u in sample:
        relevant = set(test_likes[test_likes.userId == u]["movieId"].astype(int))
        if not relevant:
            continue
        recs = model.recommend_for_known_user(int(u), top_n=k)
        rec_ids = set(recs["movieId"].astype(int))
        hits = len(rec_ids & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    return {
        "precision@k": float(np.mean(precisions)) if precisions else float("nan"),
        "recall@k": float(np.mean(recalls)) if recalls else float("nan"),
        "k": k,
        "users": len(precisions),
    }


def cold_start_experiment(ratings: pd.DataFrame, movies: pd.DataFrame,
                          n_test_users: int = 60, keep: int = 3,
                          k: int = 10, like_threshold: float = 4.0,
                          seed: int = 42) -> pd.DataFrame:
    """
    Simulate cold-start users: pick users with enough ratings, keep only a few
    of their ratings as "known history", hide the rest, and compare:
      (a) popularity-only baseline
      (b) content-only (from the few known ratings)
      (c) adaptive hybrid

    We measure Recall@K against the user's hidden highly-rated movies.
    """
    rng = np.random.default_rng(seed)

    counts = ratings.groupby("userId").size()
    rich_users = np.array(counts[counts >= keep + 8].index.to_numpy(), copy=True)
    rng.shuffle(rich_users)
    chosen = rich_users[:n_test_users]

    # Build the "warm" training set = everyone's ratings EXCEPT the hidden
    # portion of the chosen cold-start users.
    hidden_rows, known_rows = [], []
    for u in chosen:
        ur = ratings[ratings.userId == u].sample(frac=1.0, random_state=seed)
        known_rows.append(ur.iloc[:keep])
        hidden_rows.append(ur.iloc[keep:])
    known = pd.concat(known_rows)
    hidden = pd.concat(hidden_rows)

    others = ratings[~ratings.userId.isin(chosen)]
    train = pd.concat([others, known])

    model = HybridRecommender(cold_start_k=10).fit(train, movies, cf_verbose=False)

    results = {"popularity": [], "content": [], "hybrid": []}
    for u in chosen:
        relevant = set(hidden[(hidden.userId == u) & (hidden.rating >= like_threshold)]
                       ["movieId"].astype(int))
        if not relevant:
            continue
        known_u = known[known.userId == u][["movieId", "rating"]]

        pop = set(model.popular_items(k)["movieId"].astype(int))
        con = set(model.cb.recommend(known_u, top_n=k)["movieId"].astype(int))
        hyb = set(model.recommend_for_new_user(known_u, top_n=k)["movieId"].astype(int))

        results["popularity"].append(len(pop & relevant) / len(relevant))
        results["content"].append(len(con & relevant) / len(relevant))
        results["hybrid"].append(len(hyb & relevant) / len(relevant))

    summary = pd.DataFrame({
        "strategy": list(results.keys()),
        f"recall@{k}": [np.mean(v) if v else float("nan") for v in results.values()],
        "users_evaluated": [len(v) for v in results.values()],
    })
    return summary
