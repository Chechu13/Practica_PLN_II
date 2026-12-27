"""Pruebas de la reproducción sin modelo de las opciones B y C.

La pasada guardada se construye aquí: las predicciones reales no están en el
repositorio.
"""
import json

import pytest

pytest.importorskip("langgraph")

from scripts.agents.replay_flow_options import (  # noqa: E402
    ReplayMismatch,
    bootstrap_interval,
    compare,
    mcnemar_exact,
    replay_question,
    replay_run,
)
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402

QUESTION = "Where is the tower?"
FOLLOW_UP = "tower location"
REJECTED = {"supported": False, "issues": ["no"], "follow_up_queries": [FOLLOW_UP]}
FOUND = {"coverage": "sufficient", "relevant_ids": ["C1"], "next_query": ""}
# Planner, Step Definer, Extractor, Synthesizer y Validator; y otra vez los tres
# últimos tras el rechazo. El borrador se repite y se vuelve a rechazar.
ANSWERS = [
    {"information_needs": [QUESTION], "needs_multiple_steps": False},
    {"steps": ["otra"]}, FOUND, "Paris", REJECTED, FOUND, "Paris", REJECTED,
]
CONFIG = {
    "max_steps": 3, "max_extractor_queries": 2, "max_validation_retries": 1,
    "synthesizer_prompt": "Answer.", "extractor_passages": 1,
    "accept_repeated_draft": False, "skip_step_definer": False,
}


class OrderedLLM:
    def __init__(self, answers):
        self.answers = iter(answers)

    def generate(self, question, context, system_prompt):
        return next(self.answers)


class OnePassage:
    def retrieve(self, query):
        return {"context": "The tower is in Paris.", "context_id": "c1", "source": "local"}


@pytest.fixture
def saved_row():
    """Pregunta guardada como lo hace run_multi_agent.py, con 10 tokens por llamada."""
    outputs = [item if isinstance(item, str) else json.dumps(item) for item in ANSWERS]
    result = MultiAgentPipeline(
        OrderedLLM(outputs), OnePassage(), synthesizer_prompt="Answer."
    ).run(QUESTION)
    return {
        "question_id": "q001", "question": QUESTION, "reference": "Paris",
        "has_answer": True, "prediction": result["answer"], "trace": result["trace"],
        "llm_call_details": [
            {"raw_output": text, "input_tokens": 10, "output_tokens": 1} for text in outputs
        ],
        "retrievals": [
            {"query": query, **OnePassage().retrieve(query)}
            for query in (QUESTION, FOLLOW_UP)
        ],
    }


def test_each_option_only_removes_its_own_call(saved_row):
    replayed = replay_question(saved_row, CONFIG)

    summary = {
        name: (row["prediction"], row["llm_calls"], row["input_tokens"])
        for name, row in replayed.items()
    }
    assert summary == {
        "sin opciones": ("", 8, 80),
        "B": ("Paris", 7, 70),
        "C": ("", 7, 70),
        "B+C": ("Paris", 6, 60),
    }


def test_rejects_a_run_that_is_not_reproduced(saved_row):
    with pytest.raises(ReplayMismatch, match="q001"):
        replay_question({**saved_row, "prediction": "Rome"}, CONFIG)


def test_rejects_leftover_answers(saved_row):
    extra = [*saved_row["llm_call_details"], saved_row["llm_call_details"][0]]
    with pytest.raises(ReplayMismatch, match="q001"):
        replay_question({**saved_row, "llm_call_details": extra}, CONFIG)


def test_reads_a_saved_run(saved_row, tmp_path):
    (tmp_path / "experiment_config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    (tmp_path / "predictions.jsonl").write_text(json.dumps(saved_row) + "\n", encoding="utf-8")

    assert [row["prediction"] for row in replay_run(tmp_path)["B"]] == ["Paris"]


def test_statistics_match_the_values_registered_for_e006():
    # E-006 menos E-005: 7 preguntas mejoran, 1 empeora y 62 no cambian.
    low, high = bootstrap_interval([1] * 7 + [-1] + [0] * 62)

    assert (round(100 * low, 2), round(100 * high, 2)) == (1.43, 17.14)
    assert mcnemar_exact(7, 1) == 0.0703125
    assert mcnemar_exact(0, 0) == 1


def test_compare_pairs_questions():
    def rows(**predictions):
        return [
            {"question_id": key, "reference": "yes", "prediction": value}
            for key, value in predictions.items()
        ]

    result = compare(rows(q1="no", q2="yes", q3="no"), rows(q1="yes", q2="no", q3="other"))

    assert (result["wins"], result["losses"]) == (["q1"], ["q2"])
    assert result["changed_answers"] == ["q1", "q2", "q3"]
    with pytest.raises(ValueError):
        compare(rows(q1="no"), rows(q2="no"))
