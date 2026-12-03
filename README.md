# 🎬 Sparkle Movie

A movie recommendation system built with **Apache Spark (PySpark)** on the **MovieLens** dataset.

> *Apache Spark can process petabytes of data in seconds by distributing the work across many machines — this project uses it to answer one question: how do we recommend the right movie to the right user?*

---

## 1. Context

We work for a video streaming platform that wants to improve the user experience with **personalized recommendations**. Using the MovieLens ratings, we build, tune and compare **three recommendation approaches**, then produce recommendations for a set of fictional users with very different tastes.

## 2. The data

**MovieLens `ml-latest-small`** (GroupLens Research, University of Minnesota):

| File | Content | Size |
|---|---|---|
| `data/ratings.csv` | `userId, movieId, rating, timestamp` | 100,836 ratings by 610 users |
| `data/movies.csv` | `movieId, title, genres` | 9,742 movies |

Ratings range from 0.5 to 5.0 stars. The data was verified to be clean: no missing values, no duplicates, all ratings inside the official scale.

## 3. Repository structure

```
sparkle-movie/
├── data/                      # the MovieLens dataset (ratings + movies)
├── notebooks/
│   ├── 01_exploration.ipynb   # loading, cleaning, analysis, visualizations
│   └── 02_modeling.ipynb      # the three recommenders + evaluation
├── exports/tableau/           # aggregated CSVs used for the Tableau charts
├── requirements.txt           # pinned Python dependencies
└── README.md
```

## 4. How to run

Requirements: **Python 3.10+** and **Java 17 or 21** (Spark runs on the JVM).

```bash
pip install -r requirements.txt
jupyter notebook
```

Then run `notebooks/01_exploration.ipynb` and `notebooks/02_modeling.ipynb` from top to bottom. All random seeds are fixed, so the results are reproducible.

## 5. Exploratory analysis — key findings

- **Best-rated movies** (minimum 50 ratings): consensus classics — *The Shawshank Redemption* leads with a 4.43 average.
- **Most popular genres**: Drama (41,928 ratings) and Comedy (39,053) dominate the volume; niche genres like Film-Noir have the *highest averages* — being watched and being loved are different signals.
- **Rating behavior**: users rate positively overall (global mean 3.5; the most frequent rating is 4.0).

Visualizations were produced with **matplotlib** (in the notebooks) and **Tableau Desktop** (from the CSVs in `exports/tableau/`).

## 6. The three recommendation approaches

| Approach | How it works | Library |
|---|---|---|
| **ALS** — collaborative filtering | Factorizes the user × movie rating matrix into hidden "taste factors" and predicts the missing ratings | Spark MLlib |
| **Content-based** | TF-IDF vectors on movie genres + cosine similarity between a user's taste profile and every movie | scikit-learn |
| **KNN** — user-based | Finds the 20 most similar users and scores movies by their similarity-weighted ratings | scikit-learn |

A **popularity rule** (recommend only movies with ≥ 50 ratings) is applied to all three, as a real platform would.

## 7. Results

ALS was tuned on a grid of `rank` × `regParam` × `maxIter` (best: rank 20, regParam 0.1, 15 iterations). All approaches were evaluated on 592 users with an 80/20 train/test split:

| Method | RMSE | Precision@10 | Coverage |
|---|---|---|---|
| ALS | **0.877** | 0.109 | 0.765 |
| Content-based | — | 0.061 | **0.909** |
| KNN | — | **0.202** | 0.765 |

**Conclusion of the comparison:** the three methods are complementary. KNN is the best at guessing future likes, ALS is the only one that predicts rating values and scales to massive data, and content-based is the only one that can recommend a brand-new movie (no item cold start) while covering the widest catalog. A production system would combine them into a hybrid.

## 8. Dataset citation

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>
