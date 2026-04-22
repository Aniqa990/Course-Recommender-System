"""
Unit tests for the Hybrid Course Recommender System.
Run: python -m pytest tests.py -v
"""

import pytest
import pandas as pd
import numpy as np
from recommender import (
    load_and_clean,
    ContentBasedFilter,
    knowledge_filter,
    compute_penalty,
    hybrid_score,
    CourseRecommender,
)

# ─── Fixture: tiny synthetic dataset ────────────────────────────────────────

SAMPLE_CSV = "/tmp/test_coursera.csv"

SAMPLE_DATA = pd.DataFrame({
    "course_title":            ["Intro to ML", "Python for Beginners", "Advanced NLP", "Web Design"],
    "course_organization":     ["Stanford",     "Google",               "DeepMind",     "Meta"],
    "course_Certificate_type": ["Course",       "Course",               "Specialization","Course"],
    "course_difficulty":       ["Beginner",     "Beginner",             "Advanced",      "Intermediate"],
    "course_rating":           [4.7,            4.2,                    3.1,             4.0],
    "course_students_enrolled":["50000",        "120000",               "800",           "15000"],
    "course_description": [
        "Machine learning fundamentals with scikit-learn and Python.",
        "Learn Python programming from scratch.",
        "Advanced NLP with transformers and BERT.",
        "CSS, HTML, and responsive design.",
    ],
    "course_skills": [
        "Machine Learning, Python, scikit-learn",
        "Python, Programming, Basics",
        "NLP, Transformers, BERT, Deep Learning",
        "HTML, CSS, JavaScript, Design",
    ],
})

SAMPLE_DATA.to_csv(SAMPLE_CSV, index=False)


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestLoadAndClean:
    def test_loads_rows(self):
        df = load_and_clean(SAMPLE_CSV)
        assert len(df) == 4

    def test_enrollment_parsed(self):
        df = load_and_clean(SAMPLE_CSV)
        assert df["course_students_enrolled"].iloc[0] == 50000.0

    def test_difficulty_lowercase(self):
        df = load_and_clean(SAMPLE_CSV)
        assert df["course_difficulty"].iloc[0] == "beginner"


class TestContentBasedFilter:
    def setup_method(self):
        self.df = load_and_clean(SAMPLE_CSV)
        self.cbf = ContentBasedFilter(self.df)

    def test_scores_length(self):
        scores = self.cbf.score("machine learning python")
        assert len(scores) == len(self.df)

    def test_ml_query_ranks_ml_course_first(self):
        scores = self.cbf.score("machine learning scikit-learn")
        top_idx = scores.argmax()
        assert self.df.iloc[top_idx]["course_title"] == "Intro to ML"

    def test_nlp_query_ranks_nlp_course_first(self):
        scores = self.cbf.score("NLP transformers BERT deep learning")
        top_idx = scores.argmax()
        assert "NLP" in self.df.iloc[top_idx]["course_title"]


class TestKnowledgeFilter:
    def setup_method(self):
        self.df = load_and_clean(SAMPLE_CSV)

    def test_beginner_filter(self):
        mask = knowledge_filter(self.df, difficulty="beginner")
        filtered = self.df[mask]
        assert all(filtered["course_difficulty"] == "beginner")
        assert len(filtered) == 2

    def test_advanced_filter(self):
        mask = knowledge_filter(self.df, difficulty="advanced")
        filtered = self.df[mask]
        assert len(filtered) == 1
        assert filtered.iloc[0]["course_title"] == "Advanced NLP"

    def test_no_filter_returns_all(self):
        mask = knowledge_filter(self.df)
        assert mask.sum() == 4


class TestComputePenalty:
    def test_high_quality_course_no_penalty(self):
        penalty, reasons = compute_penalty(4.8, 50000, 3.5, 1000)
        assert penalty == 1.0
        assert reasons == []

    def test_low_rating_penalised(self):
        penalty, reasons = compute_penalty(3.1, 50000, 3.5, 1000)
        assert penalty < 1.0
        assert any("Rating" in r for r in reasons)

    def test_low_enrollment_penalised(self):
        penalty, reasons = compute_penalty(4.5, 100, 3.5, 1000)
        assert penalty < 1.0
        assert any("enrolled" in r.lower() or "enrollment" in r.lower() for r in reasons)

    def test_both_penalties_multiplicative(self):
        p_both, _ = compute_penalty(3.0, 200, 3.5, 1000)
        p_rating, _ = compute_penalty(3.0, 50000, 3.5, 1000)
        p_enroll, _ = compute_penalty(4.5, 200, 3.5, 1000)
        assert abs(p_both - p_rating * p_enroll) < 1e-9

    def test_zero_rating(self):
        penalty, reasons = compute_penalty(0, 5000, 3.5, 1000)
        assert penalty == 0.5
        assert reasons


class TestHybridScore:
    def test_zero_cbf_gives_zero_hybrid(self):
        cbf = np.array([0.0, 0.0, 0.0])
        result = hybrid_score(cbf)
        assert np.all(result == 0.0)

    def test_nonzero_cbf_gets_kbf_bonus(self):
        cbf = np.array([0.5, 0.0, 0.3])
        result = hybrid_score(cbf, cbf_weight=0.7, kbf_weight=0.3)
        assert result[0] > 0
        assert result[1] == 0
        assert result[2] > 0


class TestCourseRecommender:
    def setup_method(self):
        self.rec = CourseRecommender(SAMPLE_CSV)

    def test_returns_results(self):
        results = self.rec.recommend("machine learning python", top_n=3)
        assert len(results) > 0

    def test_rank_is_sequential(self):
        results = self.rec.recommend("python programming")
        ranks = [r["rank"] for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_final_score_descending(self):
        results = self.rec.recommend("machine learning")
        scores = [r["final_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_constraint_respected(self):
        results = self.rec.recommend("machine learning", difficulty="beginner")
        for r in results:
            assert r["difficulty"].lower() == "beginner"

    def test_empty_query_returns_empty(self):
        results = self.rec.recommend("   ")
        assert results == []
