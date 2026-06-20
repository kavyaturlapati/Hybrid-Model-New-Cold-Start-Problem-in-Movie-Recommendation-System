"""
Main pipeline: load data, train the hybrid model, run all evaluations, and
print example recommendations (including cold-start demos).

Run from the project root:
    python scripts/train_and_evaluate.py
"""

import os
import sys

# make `src` importable when run from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.data_loader import load_data
from src.hybrid import HybridRecommender
from src.collaborative import MatrixFactorizationCF
from src import evaluation as ev

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    section("1. LOAD DATA")
    ratings, movies = load_data("data")

    section("2. TRAIN/TEST SPLIT + CF RATING ACCURACY")
    train, test = ev.train_test_split_ratings(ratings, test_size=0.2)
    cf = MatrixFactorizationCF(n_factors=50, n_epochs=15, verbose=True).fit(train)
    rmse = ev.evaluate_cf_rmse(cf, test)
    print(f"\nCF held-out  RMSE={rmse['rmse']:.4f}  MAE={rmse['mae']:.4f}  "
          f"(on {rmse['n']:,} predictable pairs)")

    section("3. TRAIN FULL HYBRID MODEL")
    model = HybridRecommender(cold_start_k=10).fit(train, movies, cf_verbose=False)

    section("4. TOP-N RANKING QUALITY (Precision/Recall@10)")
    pr = ev.precision_recall_at_k(model, train, test, k=10, n_users=100)
    print(f"Precision@10 = {pr['precision@k']:.4f}")
    print(f"Recall@10    = {pr['recall@k']:.4f}")
    print(f"(averaged over {pr['users']} users)")

    section("5. COLD-START EXPERIMENT (only 3 known ratings per user)")
    cold = ev.cold_start_experiment(ratings, movies, n_test_users=60, keep=3, k=10)
    print(cold.to_string(index=False))
    print("\nThe hybrid should beat popularity-only and match/beat content-only,")
    print("because it adapts between content and collaborative signal.")

    section("6. EXAMPLE RECOMMENDATIONS")
    some_user = int(train["userId"].value_counts().index[0])
    print(f"\n(a) Known/active user #{some_user}:")
    print(model.recommend_for_known_user(some_user, top_n=5)
          [["title", "genres", "score", "strategy", "alpha_cf_weight"]].to_string(index=False))

    print("\n(b) Brand-new user who liked a couple of movies (user cold start):")
    liked = movies.sample(2, random_state=1)[["movieId"]].copy()
    liked["rating"] = [5.0, 4.5]
    print("    seed ratings:", liked.to_dict("records"))
    print(model.recommend_for_new_user(liked, top_n=5)
          [["title", "genres", "score", "strategy", "alpha_cf_weight"]].to_string(index=False))

    print("\n(c) Coldest start: user only names genres they like:")
    print(model.recommend_by_genres(["Action", "Sci-Fi"], top_n=5)
          [["title", "genres", "score", "strategy"]].to_string(index=False))

    print("\nDone. ✅")


if __name__ == "__main__":
    main()
