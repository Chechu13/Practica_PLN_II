from src.evaluation.retrieval_metrics import (
    answer_in_context,
    answer_match_at_k,
    fallback_metrics,
    ranking_metrics,
)


def test_ranking_metrics_uses_single_gold_context_and_rank_discount():
    records = [
        {"gold_context_id": "a", "v1_ids": ["a", "b", "c"], "has_answer": True},
        {"gold_context_id": "b", "v1_ids": ["x", "b", "a"], "has_answer": True},
        {"gold_context_id": None, "v1_ids": ["z"], "has_answer": False},
    ]

    metrics = ranking_metrics(records, "v1_ids", 2)

    assert metrics["n_labeled"] == 2
    assert metrics["hit_rate"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["precision_at_k"] == 0.5
    assert metrics["mrr"] == 0.75
    assert metrics["ndcg_at_k"] == round((1 + 1 / 1.5849625007) / 2, 4)


def test_answer_in_context_normalizes_case_and_punctuation():
    assert answer_in_context("US$100,000", "The prize was US$100,000.") is True
    assert answer_in_context("New York Times", "The New York Times acquired it.") is True
    assert answer_in_context("Paris", "London is the capital.") is False
    assert answer_in_context("", "Any context") is None


def test_answer_match_at_k_is_a_diagnostic_for_answerable_rows():
    records = [
        {"has_answer": True, "answer_matches": [False, True]},
        {"has_answer": True, "answer_matches": [False, False]},
        {"has_answer": False, "answer_matches": [False]},
    ]

    assert answer_match_at_k(records, "answer_matches", 2) == {
        "n_answerable": 2,
        "answer_string_hit_rate": 0.5,
    }


def test_fallback_metrics_reports_abstention_and_evidence_separately():
    rows = [
        {
            "has_answer": True,
            "gold_context_id": "gold-1",
            "v1_fallback_source": "local",
            "v1_fallback_context_id": "gold-1",
            "v1_fallback_answer_in_context": True,
            "v1_retrieval_seconds": 0.1,
            "v1_fallback_seconds": 0.2,
        },
        {
            "has_answer": False,
            "gold_context_id": None,
            "v1_fallback_source": "web",
            "v1_fallback_context_id": "url",
            "v1_fallback_answer_in_context": None,
            "v1_retrieval_seconds": 0.2,
            "v1_fallback_seconds": 0.5,
        },
        {
            "has_answer": True,
            "gold_context_id": None,
            "v1_fallback_source": "none",
            "v1_fallback_context_id": "none",
            "v1_fallback_answer_in_context": None,
            "v1_retrieval_seconds": 0.3,
            "v1_fallback_seconds": 0.3,
        },
    ]

    metrics = fallback_metrics(rows, "v1")

    assert metrics["coverage"] == 0.6667
    assert metrics["answerable_accept_rate"] == 0.5
    assert metrics["unanswerable_abstention_rate"] == 0.0
    assert metrics["false_accept_rate"] == 1.0
    assert metrics["gold_context_match_rate"] == 1.0
    assert metrics["answer_string_match_rate"] == 1.0
    assert metrics["mean_local_retrieval_seconds"] == 0.2
    assert metrics["mean_fallback_seconds"] == 0.333333
