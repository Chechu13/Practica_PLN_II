"""Pruebas de la comparación entre variantes del multiagente, con datos inventados."""
import json
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from scripts.agents import compare_flow_variants as module  # noqa: E402
from scripts.agents.compare_base_models import ERROR_PREDICTION  # noqa: E402
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402


def make_row(question_id, prediction, reference="", calls=5):
    return {
        "question_id": question_id, "has_answer": bool(reference),
        "reference": reference, "prediction": prediction, "error": None,
        "llm_calls": calls, "input_tokens": 100 * calls, "output_tokens": 10 * calls,
        "web_searches": 0, "retrievals": [],
    }


# Una mejora, una empeora y otra se contesta sin tener respuesta.
OLD = [make_row("q1", "", "yes"), make_row("q2", "yes", "yes"), make_row("q3", "")]
NEW = [
    make_row("q1", "yes", "yes", 3), make_row("q2", "", "yes", 3),
    make_row("q3", "yes", calls=3),
]


def test_compares_hits_false_accepts_and_cost():
    result = module.compare_variant(OLD, NEW)

    assert (result["respondibles"]["wins"], result["respondibles"]["losses"]) == (
        ["q1"], ["q2"],
    )
    assert result["respondibles"]["em"]["difference"] == 0
    # En todas también cuenta la abstención correcta que se pierde.
    assert result["todas"]["losses"] == ["q2", "q3"]
    assert result["todas"]["em"]["difference"] == pytest.approx(-100 / 3)
    assert result["false_accepts"] == (0, 1)
    assert result["cost"] == {
        "llm_calls": (15, 9), "input_tokens": (1500, 900), "output_tokens": (150, 90),
    }


def test_main_warns_about_settings_that_should_not_change(tmp_path, monkeypatch, capsys):
    paths = []
    for name, rows, max_length in (("old", OLD, 4096), ("new", NEW, 2048)):
        path = tmp_path / name
        path.mkdir()
        config = {"model": "m", "run_status": "completed", "max_length": max_length}
        (path / "experiment_config.json").write_text(json.dumps(config), encoding="utf-8")
        (path / "predictions.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
        paths.append(str(path))
    ids = tmp_path / "ids.txt"
    ids.write_text("q1\nq2\nq3", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "script", "--reference", paths[0], "--variant", paths[1],
        "--question-ids", str(ids),
    ])

    module.main()

    output = capsys.readouterr().out
    assert "[new] menos [old]" in output
    assert "AVISO: ajustes distintos: max_length ***" in output
    assert "falsos aceptados: de 0 a 1 (+1)" in output
    assert "llm_calls: de 15 a 9 (-40.0 %)" in output


# --- Criterio de T-005 ------------------------------------------------------

def version(agents, hits, accepted=0, pending=(), replay=False):
    return {
        "name": f"{agents}ag", "agents": agents, "hits": hits, "replay": replay,
        "false_accepts": accepted, "pending": list(pending),
    }


REFERENCE = version(5, 91, 2)


@pytest.mark.parametrize(("three", "two", "expected"), [
    # Justo en el límite: mismos aciertos y un falso aceptado más.
    ((91, 3), (90, 2), "3ag"),
    ((90, 2), (91, 3), "2ag"),
    # Más aciertos no compensa dos falsos aceptados más.
    ((91, 3), (100, 4), "3ag"),
    # Cumplen las dos: la de más aciertos y, si empatan, la más pequeña.
    ((95, 2), (94, 2), "3ag"),
    ((95, 2), (95, 3), "2ag"),
    # Ninguna cumple.
    ((90, 2), (100, 4), "5ag"),
])
def test_criterion(three, two, expected):
    candidates = {3: version(3, *three), 2: version(2, *two)}
    assert module.choose_version(REFERENCE, candidates)["name"] == expected


def test_nothing_is_chosen_with_pending_questions_or_a_missing_version():
    three = version(3, 95)
    pending = version(2, 80, pending=["q1"])
    assert module.choose_version(REFERENCE, {3: three, 2: pending}) is None
    assert module.choose_version(REFERENCE, {3: three}) is None


def test_four_agents_are_not_a_candidate_and_a_real_run_beats_the_replay():
    replayed, real = version(2, 95, replay=True), version(2, 94)
    versions = [version(4, 120), version(3, 95), replayed, real]

    candidates = module.select_candidates(versions)

    assert set(candidates) == {3, 2}
    assert candidates[2] is real
    with pytest.raises(ValueError, match="dos pasadas de 2 agentes"):
        module.select_candidates([real, version(2, 93)])


@pytest.mark.parametrize(("config", "without_validator", "expected"), [
    ({}, False, 5),
    ({"skip_step_definer": True}, True, 4),
    ({"skip_planner": True}, False, 3),
    ({"skip_planner": True}, True, 2),
    ({"skip_planner": True, "skip_validator": True}, False, 2),
])
def test_count_agents(config, without_validator, expected):
    assert module.count_agents(config, without_validator) == expected


def test_errors_count_against_a_real_run_but_are_pending_in_a_replay():
    failed = {**make_row("q3", ERROR_PREDICTION), "error": "RuntimeError()"}
    rows = [OLD[1], failed]

    real = module.make_version("real", {}, rows)
    replayed = module.make_version("replay", {}, rows, replay=True)

    assert (real["hits"], real["false_accepts"], real["pending"]) == (1, 1, [])
    assert replayed["pending"] == ["q3"]


# --- main() con --without-validator y pasadas del pipeline real ---------------

QUESTION = "Where is the tower?"
FOUND = {"coverage": "sufficient", "relevant_ids": ["C1"], "next_query": ""}
REJECTED = {"supported": False, "issues": [], "follow_up_queries": []}


class OnePassage:
    def retrieve(self, query):
        return {"context": "The tower is in Paris.", "context_id": "c1", "source": "local"}


def save_run(path, answers, failed=False, **options):
    """Guarda una pasada en la que el Validator rechaza todos los borradores.

    q1 es respondible y q2 no; ``failed`` pone un error en q1.
    """
    outputs = [item if isinstance(item, str) else json.dumps(item) for item in answers]
    pending = iter(outputs)
    llm = SimpleNamespace(generate=lambda **_: next(pending))
    result = MultiAgentPipeline(
        llm, OnePassage(), synthesizer_prompt="Answer.", **options
    ).run(QUESTION)
    row = {
        **make_row("q1", result["answer"], "Paris", calls=len(outputs)),
        "question": QUESTION, "trace": result["trace"],
        "llm_call_details": [
            {"raw_output": text, "input_tokens": 100, "output_tokens": 10}
            for text in outputs
        ],
        "retrievals": [
            {"query": QUESTION, "web_searches": [], **OnePassage().retrieve(QUESTION)}
        ],
    }
    answered = dict(row)
    if failed:
        row.update(prediction=None, error="RuntimeError()")
        del row["trace"]
    rows = [row, {**answered, "question_id": "q2", "reference": "", "has_answer": False}]
    config = {
        "model": "m", "run_status": "completed", "max_steps": 3,
        "max_extractor_queries": 2, "max_validation_retries": 1,
        "synthesizer_prompt": "Answer.", "extractor_passages": 1, **options,
    }
    path.mkdir()
    (path / "experiment_config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "predictions.jsonl").write_text(
        "\n".join(json.dumps(item) for item in rows), encoding="utf-8"
    )
    return str(path)


def run_main(tmp_path, monkeypatch, failed):
    plan = {"information_needs": [QUESTION], "needs_multiple_steps": False}
    five = save_run(
        tmp_path / "five", [plan, FOUND, "Paris", REJECTED], skip_step_definer=True
    )
    three = save_run(
        tmp_path / "three", [FOUND, "Paris", REJECTED], failed, skip_planner=True
    )
    ids = tmp_path / "ids.txt"
    ids.write_text("q1\nq2", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "script", "--reference", five, "--variant", three, "--without-validator",
        "--question-ids", str(ids),
    ])
    module.main()


def test_main_applies_the_criterion_to_the_replay(tmp_path, monkeypatch, capsys):
    run_main(tmp_path, monkeypatch, failed=False)

    output = capsys.readouterr().out
    assert "five (5 agentes): aciertos 1/2, falsos aceptados 0/1, referencia" in output
    four = "five, sin Validator (replay) (4 agentes): aciertos 1/2, falsos aceptados 1/1"
    assert f"{four}, solo informativa, NO es candidata" in output
    assert "three (3 agentes): aciertos 1/2, falsos aceptados 0/1, cumple" in output
    two = "three, sin Validator (replay) (2 agentes)"
    assert f"{two}: aciertos 1/2, falsos aceptados 1/1, cumple" in output
    assert f"VERSIÓN ELEGIDA: {two}" in output


def test_main_does_not_decide_when_the_replay_has_an_error(tmp_path, monkeypatch, capsys):
    run_main(tmp_path, monkeypatch, failed=True)

    output = capsys.readouterr().out
    assert "AVISO: 1 preguntas con error: ['q1']. La versión sin Validator" in output
    assert "VERSIÓN ELEGIDA: SIN DECIDIR, hay preguntas pendientes" in output
