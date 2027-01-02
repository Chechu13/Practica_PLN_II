"""Pruebas del recálculo de Gemma 4 E4B con las respuestas guardadas."""
import json
import shutil

import pytest

from scripts.experiments.recalculate_gemma4_e4b import (
    RESULTS_DIR,
    clean_prediction,
    correct_rows,
    recalculate,
    summarize,
)


def make_row(prediction, reference):
    return {
        "dataset_index": 0, "prediction": prediction, "reference": reference,
        "has_answer": bool(reference),
    }


@pytest.mark.parametrize(("raw", "expected"), [
    ("12%<turn|><turn|>\n<eos>", "12%"),
    ("Larian Studios<turn|><turn|>texto<turn|>\n<eos>", "Larian Studios"),
    ("<turn|><turn|><eos>", ""),
    ("Dimorphos", "Dimorphos"),
    ("<empty><turn|>", "<empty>"),
])
def test_keeps_only_the_text_before_the_end_of_turn(raw, expected):
    assert clean_prediction(raw) == expected


def test_range_and_empty_mark_are_reported_apart():
    rows = correct_rows([
        make_row("Paris<turn|>", "Paris"),
        make_row("Rome<turn|>", "Paris"),
        make_row("Paris", "Paris"),
        make_row("<empty><turn|>", ""),
    ])
    summary = summarize(rows)

    assert summary["overall"]["exact_match"] == 50.0
    assert summary["predictions_without_end_mark"] == 1
    assert summary["exact_match_range"] == [25.0, 50.0]
    assert summary["false_answers"] == 1
    assert summary["overall_if_empty_mark_is_abstention"]["exact_match"] == 75.0


def test_saved_answers_give_the_published_figures(tmp_path):
    """Las cifras del README y del registro salen de las respuestas guardadas."""
    for version in ("base", "finetuned"):
        shutil.copy(RESULTS_DIR / f"{version}_predictions.json", tmp_path)
    metrics = recalculate(tmp_path)
    published = RESULTS_DIR / "corrected" / "metrics.json"
    assert metrics == json.loads(published.read_text(encoding="utf-8"))
    base, finetuned = metrics["base"], metrics["finetuned"]

    assert (base["overall"]["exact_match"], base["overall"]["f1_score"]) == (54.29, 59.81)
    assert base["predictions_without_end_mark"] == 17
    assert base["exact_match_range"] == [50.0, 74.29]
    assert base["overall_if_empty_mark_is_abstention"]["exact_match"] == 62.86
    assert (
        finetuned["overall"]["exact_match"], finetuned["overall"]["f1_score"]
    ) == (78.57, 84.1)
    assert finetuned["predictions_without_end_mark"] == 0
