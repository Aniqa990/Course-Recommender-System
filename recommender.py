"""
Hybrid Course Recommender System
=================================
Implements:
  1. Content-Based Filtering (TF-IDF + Cosine Similarity)
  2. Knowledge-Based Filtering (Constraint Satisfaction)
  3. Penalty-Based Re-Ranking (Rating + Enrollment penalties)

Dataset: Coursera Course Dataset 2023
  https://www.kaggle.com/datasets/tianyimasf/coursera-course-dataset


"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import math
import re


# ─────────────────────────────────────────────
# 1.  DATA LOADING & CLEANING
# ─────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load the Coursera 2023 CSV and normalise column names.
    Expected columns (Kaggle dataset):
        course_title, course_organization, course_Certificate_type,
        course_difficulty, course_rating, course_students_enrolled,
        course_description, course_skills
    """
    df = pd.read_csv(path)

    # ── normalise column names ──────────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # common alternative column names in this dataset
    rename_map = {
        "name":                 "course_title",
        "title":                "course_title",
        "organization":         "course_organization",
        "certificate_type":     "course_certificate_type",
        "difficulty":           "course_difficulty",
        "rating":               "course_rating",
        "students_enrolled":    "course_students_enrolled",
        "enrolled":             "course_students_enrolled",
        "description":          "course_description",
        "skills":               "course_skills",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns},
              inplace=True)

    # ── coerce types ────────────────────────────────────────────────────
    df["course_rating"] = pd.to_numeric(df.get("course_rating", np.nan),
                                         errors="coerce").fillna(0.0)

    # enrolled might be "1.2k" or "1,200" – clean both
    if "course_students_enrolled" in df.columns:
        df["course_students_enrolled"] = (
            df["course_students_enrolled"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        def parse_enrollment(val):
            val = val.lower().strip()
            if val in ("", "nan"):
                return 0
            multipliers = {"k": 1_000, "m": 1_000_000}
            for suffix, mult in multipliers.items():
                if val.endswith(suffix):
                    try:
                        return float(val[:-1]) * mult
                    except ValueError:
                        return 0
            try:
                return float(val)
            except ValueError:
                return 0
        df["course_students_enrolled"] = (
            df["course_students_enrolled"].apply(parse_enrollment)
        )
    else:
        df["course_students_enrolled"] = 0.0

    # ── fill missing text ───────────────────────────────────────────────
    for col in ["course_title", "course_description", "course_skills",
                "course_difficulty", "course_certificate_type",
                "course_organization"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    df["course_difficulty"] = df["course_difficulty"].str.strip().str.lower()

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 2.  CONTENT-BASED FILTERING  (TF-IDF)
# ─────────────────────────────────────────────

class ContentBasedFilter:
    """
    Builds a TF-IDF matrix over course title + description + skills.
    Given a free-text query, returns cosine similarity scores.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        # combine textual fields into one corpus document per course
        self.corpus = (
            df["course_title"].str.lower() + " " +
            df["course_description"].str.lower() + " " +
            df["course_skills"].str.lower()
        ).tolist()

        self.vectorizer = TfidfVectorizer(
            max_features=10_000,
            stop_words="english",
            ngram_range=(1, 2),   # unigrams + bigrams
            sublinear_tf=True,    # log(1+tf) dampening
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    def score(self, query: str) -> np.ndarray:
        """Return cosine similarity of query against all courses (shape: [n])."""
        q_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        return sims


# ─────────────────────────────────────────────
# 3.  KNOWLEDGE-BASED FILTERING  (Constraints)
# ─────────────────────────────────────────────

DIFFICULTY_LEVELS = ["beginner", "intermediate", "advanced", "mixed"]

def knowledge_filter(df: pd.DataFrame,
                     difficulty: str | None = None,
                     certificate_type: str | None = None,
                     organization: str | None = None) -> pd.Index:
    """
    Hard constraint filtering – returns the boolean mask of passing rows.
    All constraints are case-insensitive substring matches.
    """
    mask = pd.Series([True] * len(df), index=df.index)

    if difficulty and difficulty.lower() not in ("any", "all", ""):
        mask &= df["course_difficulty"].str.contains(
            difficulty.lower(), case=False, na=False)

    if certificate_type and certificate_type.lower() not in ("any", "all", ""):
        mask &= df["course_certificate_type"].str.contains(
            certificate_type.lower(), case=False, na=False)

    if organization and organization.lower() not in ("any", "all", ""):
        mask &= df["course_organization"].str.contains(
            organization.lower(), case=False, na=False)

    return mask


# ─────────────────────────────────────────────
# 4.  PENALTY-BASED RE-RANKING  (Novel contrib)
# ─────────────────────────────────────────────

def compute_penalty(rating: float,
                    enrollment: float,
                    rating_threshold: float = 3.5,
                    enrollment_threshold: float = 1_000) -> tuple[float, list[str]]:
    """
    Returns (penalty_multiplier, list_of_reasons).
    penalty_multiplier ∈ (0, 1]: lower means more penalised.

    Formula (multiplicative):
        P = rating_factor × enrollment_factor
    where each factor is 1.0 if the course passes its threshold,
    or a proportional fraction otherwise.
    """
    reasons = []

    # ── rating penalty ──────────────────────────────────────────────────
    if rating <= 0:
        rating_factor = 0.5          # unknown rating — mild penalty
        reasons.append("Rating unavailable (mild penalty applied)")
    elif rating < rating_threshold:
        rating_factor = rating / rating_threshold
        reasons.append(
            f"Rating ({rating:.1f}) is below quality threshold ({rating_threshold})"
        )
    else:
        rating_factor = 1.0

    # ── enrollment penalty ──────────────────────────────────────────────
    if enrollment < enrollment_threshold:
        # smooth penalty: 0 enrolled → 0.4, at threshold → 1.0
        enrollment_factor = 0.4 + 0.6 * (enrollment / enrollment_threshold)
        if enrollment < 100:
            reasons.append(
                f"Very few enrolled students ({int(enrollment)}) — low social proof"
            )
        else:
            reasons.append(
                f"Enrollment ({int(enrollment):,}) below popularity threshold "
                f"({enrollment_threshold:,})"
            )
    else:
        enrollment_factor = 1.0

    penalty = rating_factor * enrollment_factor
    return penalty, reasons


# ─────────────────────────────────────────────
# 5.  HYBRID SCORE FUSION
# ─────────────────────────────────────────────

def hybrid_score(cbf_scores: np.ndarray,
                 cbf_weight: float = 0.7,
                 kbf_weight: float = 0.3) -> np.ndarray:
    """
    KBF acts as a hard pre-filter (courses not passing constraints already
    have their CBF score zeroed out before this call).
    KBF contributes a soft bonus of kbf_weight to every surviving course.
    """
    # surviving courses get a uniform KBF bonus
    kbf_bonus = np.where(cbf_scores > 0, kbf_weight, 0.0)
    return cbf_weight * cbf_scores + kbf_bonus


# ─────────────────────────────────────────────
# 6.  MAIN RECOMMENDER CLASS
# ─────────────────────────────────────────────

class CourseRecommender:
    """
    End-to-end hybrid recommender.

    Usage:
        rec = CourseRecommender("coursera_data.csv")
        results = rec.recommend(
            query="machine learning python data analysis",
            difficulty="beginner",
            top_n=10
        )
    """

    def __init__(self, csv_path: str,
                 rating_threshold: float = 3.5,
                 enrollment_threshold: float = 1_000):
        self.df = load_and_clean(csv_path)
        self.cbf = ContentBasedFilter(self.df)
        self.rating_threshold = rating_threshold
        self.enrollment_threshold = enrollment_threshold

        # pre-compute log-scaled enrollment for display
        max_enroll = self.df["course_students_enrolled"].max() or 1
        self.df["_enroll_norm"] = (
            np.log1p(self.df["course_students_enrolled"]) /
            np.log1p(max_enroll)
        )

    def recommend(self,
                  query: str,
                  difficulty: str | None = None,
                  certificate_type: str | None = None,
                  organization: str | None = None,
                  top_n: int = 10,
                  cbf_weight: float = 0.7,
                  kbf_weight: float = 0.3) -> list[dict]:
        """
        Returns a ranked list of up to top_n course dicts, each containing:
            title, organization, difficulty, rating, enrolled,
            skills, certificate_type, hybrid_score, final_score,
            penalty_factor, penalty_reasons, rank
        """
        if not query.strip():
            return []

        # ── Step 1: Content-Based Filtering ────────────────────────────
        cbf_scores = self.cbf.score(query)

        # ── Step 2: Knowledge-Based Filtering (hard constraints) ────────
        kb_mask = knowledge_filter(
            self.df, difficulty=difficulty,
            certificate_type=certificate_type,
            organization=organization
        )
        # zero out courses that fail constraints
        cbf_scores_filtered = cbf_scores.copy()
        cbf_scores_filtered[~kb_mask.values] = 0.0

        # ── Step 3: Hybrid Score Fusion ─────────────────────────────────
        h_scores = hybrid_score(cbf_scores_filtered, cbf_weight, kbf_weight)

        # ── Step 4: Penalty-Based Re-Ranking ────────────────────────────
        results = []
        for idx in np.where(h_scores > 0)[0]:
            row = self.df.iloc[idx]
            penalty, reasons = compute_penalty(
                rating=row["course_rating"],
                enrollment=row["course_students_enrolled"],
                rating_threshold=self.rating_threshold,
                enrollment_threshold=self.enrollment_threshold,
            )
            final = h_scores[idx] * penalty
            results.append({
                "idx":             int(idx),
                "title":           row["course_title"],
                "organization":    row["course_organization"],
                "difficulty":      row["course_difficulty"].capitalize(),
                "rating":          round(float(row["course_rating"]), 2),
                "enrolled":        int(row["course_students_enrolled"]),
                "skills":          row["course_skills"],
                "certificate_type": row["course_certificate_type"],
                "cbf_score":       round(float(cbf_scores[idx]), 4),
                "hybrid_score":    round(float(h_scores[idx]), 4),
                "penalty_factor":  round(penalty, 4),
                "final_score":     round(final, 6),
                "penalty_reasons": reasons,
            })

        # sort by final score descending
        results.sort(key=lambda x: x["final_score"], reverse=True)

        # add rank
        for rank, r in enumerate(results[:top_n], start=1):
            r["rank"] = rank

        return results[:top_n]

    def get_unique_values(self, column: str) -> list[str]:
        """Helper for populating UI dropdowns."""
        return sorted(
            self.df[column].str.strip().str.capitalize()
            .replace("", np.nan).dropna().unique().tolist()
        )
