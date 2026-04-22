# Hybrid Course Recommender System

A hybrid course recommender combining Content-Based Filtering, Knowledge-Based Filtering, and Penalty-Based Re-Ranking on the [Coursera Course Dataset 2023](https://www.kaggle.com/datasets/tianyimasf/coursera-course-dataset).

---

## Files

| File | Purpose |
|------|---------|
| `recommender.py` | Core logic: TF-IDF CBF, KBF constraint filter, penalty re-ranker, hybrid fusion |
| `app.py` | Flask web UI — full interactive interface |
| `cli.py` | Command-line interface |
| `tests.py` | 21 unit tests (pytest) |

---

## Setup

```bash
pip install scikit-learn pandas numpy streamlit
```

**Download the dataset** from Kaggle and place the CSV in the project folder:
```
https://www.kaggle.com/datasets/tianyimasf/coursera-course-dataset
```
The CSV is expected to be named `coursera_data.csv` (or set `COURSERA_CSV` env var).

---

## Usage

### Web Interface
```bash
streamlit run app.py
# Open the provided URL
```

Features:
- User registration with cold-start form (interests, difficulty, etc.)
- Login/logout
- Star courses (1-5 rating) for collaborative recommendations
- Personalized recommendations using hybrid content + collaborative filtering

### CLI
```bash
python cli.py \
  --csv coursera_data.csv \
  --query "machine learning python data analysis" \
  --difficulty beginner \
  --top 10
```

### Python API
```python
from recommender import CourseRecommender

rec = CourseRecommender("coursera_data.csv")

results = rec.recommend(
    query="machine learning python",
    difficulty="beginner",          # KBF hard constraint
    certificate_type=None,          # optional
    organization=None,              # optional
    top_n=10,
    cbf_weight=0.7,                 # KBF weight = 1 - cbf_weight
)

for r in results:
    print(r["rank"], r["title"], r["final_score"])
    if r["penalty_reasons"]:
        print("  ⚠", r["penalty_reasons"])
```

---

## Architecture

```
User Query (text + constraints)
        │
        ├──► [1] Content-Based Filter
        │         TF-IDF (title + desc + skills)
        │         → cosine similarity scores
        │
        ├──► [2] Knowledge-Based Filter
        │         Hard constraint check
        │         (difficulty / cert / org)
        │         → zero out non-passing courses
        │
        ├──► [3] Hybrid Score Fusion
        │         score = 0.7·CBF + 0.3·KBF_bonus
        │
        └──► [4] Penalty Re-Ranking  ← Novel Contribution
                  P = rating_factor × enrollment_factor
                  final = hybrid_score × P
                  + explanations logged
```

### Penalty Formula
```
rating_factor    = rating / threshold           if rating < threshold  else 1.0
enrollment_factor = 0.4 + 0.6*(enrolled/min)   if enrolled < min      else 1.0
penalty          = rating_factor × enrollment_factor  ∈ (0, 1]
final_score      = hybrid_score × penalty
```


---

## Run Tests

```bash
python -m pytest tests.py -v
# 21 tests — all should pass
```
