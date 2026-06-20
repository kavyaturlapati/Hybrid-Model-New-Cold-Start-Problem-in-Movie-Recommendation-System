# 🎬 Hybrid Movie Recommender System — Solving the Cold-Start Problem

A recommender system that blends **content-based filtering** with **collaborative
filtering**, with explicit, adaptive handling of the **cold-start problem** (new
users and new movies that have little or no rating history).

It works out of the box: if the real MovieLens dataset isn't present, the project
generates a structured synthetic dataset automatically, so every script runs
even with no internet connection.

---

## 1. What this project does

| Component | Technique | File |
|-----------|-----------|------|
| Content-based filtering | TF-IDF over movie genres + cosine similarity | `src/content_based.py` |
| Collaborative filtering | Biased matrix factorization (SGD / "SVD") | `src/collaborative.py` |
| **Hybrid + cold start** | Adaptive blend of the two | `src/hybrid.py` |
| Evaluation | RMSE, MAE, Precision@K, Recall@K, cold-start experiment | `src/evaluation.py` |
| Demo UI | Streamlit app | `app/streamlit_app.py` |

### The cold-start problem, and how it's solved

Collaborative filtering only works for users and items it has seen during
training. The moment a **new user** signs up (no ratings) or a **new movie** is
added (no ratings), pure collaborative filtering has nothing to work with.

This project solves that with an **adaptive blending weight**:

```
alpha        = n_user_ratings / (n_user_ratings + K)
final_score  = alpha * collaborative_score + (1 - alpha) * content_score
```

- **Brand-new user** (0 ratings) → `alpha = 0` → recommendations come from
  **content** (the genres of the few movies/genres they tell us) and, if we know
  literally nothing, a **popularity** fallback.
- **A few ratings** → small `alpha` → mostly content, a little collaborative.
- **Experienced user** → `alpha → 1` → mostly collaborative filtering.
- **Brand-new movie** (no ratings) → collaborative filtering can't score it, so it
  is ranked by **content similarity** to what the user likes — so new movies can
  still be recommended.

This single mechanism degrades gracefully from "know nothing" to "know a lot."

---

## 2. Project structure

```
movie-recommender-cold-start/
├── README.md                     ← you are here
├── requirements.txt
├── data/                         ← dataset goes here (auto-filled)
├── src/
│   ├── data_loader.py            ← load MovieLens or synthetic data
│   ├── content_based.py          ← TF-IDF content recommender
│   ├── collaborative.py          ← matrix-factorization recommender
│   ├── hybrid.py                 ← hybrid + cold-start logic  ★ core
│   └── evaluation.py             ← metrics + cold-start experiment
├── scripts/
│   ├── download_data.py          ← download real MovieLens (optional)
│   ├── generate_synthetic.py     ← save a synthetic dataset to CSV (optional)
│   └── train_and_evaluate.py     ← MAIN pipeline: train + evaluate + demo
├── app/
│   └── streamlit_app.py          ← interactive web demo
├── notebooks/
│   └── exploration.ipynb         ← guided walkthrough
└── tests/
    └── test_basic.py             ← smoke tests
```

---

## 3. Step-by-step: how to run it

### Step 0 — Prerequisites
- **Python 3.9+** installed. Check with:
  ```bash
  python --version
  ```
  (On some systems use `python3` instead of `python`.)

### Step 1 — Open a terminal in the project folder
Unzip the project, then:
```bash
cd movie-recommender-cold-start
```

### Step 2 — Create a virtual environment (recommended)
**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```
**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### Step 3 — Install the dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — (Optional) Download the real MovieLens data
```bash
python scripts/download_data.py
```
This fetches the small MovieLens dataset (~1 MB, 100k ratings) into `data/`.
**If you skip this or have no internet, that's fine** — the project automatically
falls back to a synthetic dataset.

### Step 5 — Run the main pipeline (train + evaluate + example recommendations)
```bash
python scripts/train_and_evaluate.py
```
This prints, in order:
1. which dataset was loaded,
2. collaborative-filtering training curve and held-out **RMSE / MAE**,
3. top-N **Precision@10 / Recall@10**,
4. the **cold-start experiment** (hybrid vs. content vs. popularity),
5. example recommendations for an existing user, a brand-new user, and a
   genre-only cold start.

### Step 6 — Launch the interactive demo (optional but fun)
```bash
streamlit run app/streamlit_app.py
```
A browser tab opens. Use the sidebar to switch between:
- **Existing user** → recommendations driven by collaborative filtering,
- **New user (pick movies)** → content-based cold start,
- **Cold start (pick genres)** → coldest start,
- **Most popular** → popularity fallback.

### Step 7 — (Optional) Run the tests
```bash
python tests/test_basic.py
# or, if you have pytest:
python -m pytest tests/ -q
```

### Step 8 — (Optional) Explore the notebook
```bash
pip install jupyter
jupyter notebook notebooks/exploration.ipynb
```

---

## 4. How to read the results

- **RMSE / MAE** — rating-prediction error for collaborative filtering (lower is
  better). On MovieLens, RMSE around 0.87–0.92 is typical for this kind of model.
- **Precision@10** — of the 10 recommended movies, what fraction the user actually
  liked in the held-out test set.
- **Recall@10** — of all the movies the user liked in the test set, what fraction
  appeared in the top 10.
- **Cold-start experiment** — each test user keeps only 3 ratings; we then compare
  Recall@10 for *popularity-only*, *content-only*, and the *hybrid*. The hybrid
  should clearly beat the popularity baseline, which is the whole point.

---

## 5. Using your own dataset

Provide two CSV files in `data/ml-latest-small/` (or directly in `data/`):
- `ratings.csv` with columns: `userId, movieId, rating`
- `movies.csv` with columns: `movieId, title, genres` (genres pipe-separated,
  e.g. `Action|Sci-Fi`)

Everything else works unchanged.

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `command not found: python` | Use `python3` (and `pip3`). |
| `ModuleNotFoundError: src` | Run scripts from the **project root**, not inside `scripts/`. |
| `download_data.py` fails | No internet — ignore it; the synthetic dataset is used automatically. |
| Streamlit won't open | Copy the `localhost` URL it prints into your browser. |
| Pipeline feels slow | Lower `n_epochs` in `scripts/train_and_evaluate.py`. |

---

## 7. Ideas to extend it (great for a project report)

- Add more content features: movie tags, cast/director, release year, plot
  embeddings (e.g. sentence-transformers).
- Replace the from-scratch matrix factorization with `implicit` ALS or a neural
  recommender, and compare.
- Learn `alpha` per user instead of using a fixed formula.
- Add diversity / novelty metrics, not just accuracy.
- Serve recommendations behind a small FastAPI endpoint.

---

## 8. How the algorithms work (quick reference)

**Content-based.** Each movie → TF-IDF vector over its genres. A user profile is
the rating-weighted average of the vectors of movies they rated (disliked movies
push the profile away). Score = cosine similarity between profile and movie.

**Collaborative filtering.** Learn latent factors so that
`rating ≈ global_mean + user_bias + item_bias + user_factors · item_factors`,
fit by stochastic gradient descent with L2 regularization.

**Hybrid.** Normalize both scores to `[0, 1]`, blend with the adaptive `alpha`,
and route new items / new users to whichever signal is available — falling back to
popularity when nothing else is known.
