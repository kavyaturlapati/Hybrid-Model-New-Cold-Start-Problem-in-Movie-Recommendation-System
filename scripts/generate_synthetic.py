"""
Generate a synthetic dataset and save it as CSV files in data/ (in the same
format as MovieLens). Useful if you want a fixed, inspectable dataset without
downloading anything.

    python scripts/generate_synthetic.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import generate_synthetic

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "synthetic"))


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    ratings, movies = generate_synthetic()
    ratings.to_csv(os.path.join(DATA_DIR, "ratings.csv"), index=False)
    movies.to_csv(os.path.join(DATA_DIR, "movies.csv"), index=False)
    print(f"[synthetic] Wrote {len(ratings):,} ratings and {len(movies):,} movies to {DATA_DIR}")


if __name__ == "__main__":
    main()
