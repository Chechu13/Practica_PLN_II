"""Pruebas del cálculo del criterio de T-006 con pasadas inventadas."""
import json
import sys

import pytest

pytest.importorskip("langgraph")

from scripts.agents import compare_base_models as module  # noqa: E402
from scripts.agents.replay_flow_options import bootstrap_interval  # noqa: E402

IDS = [f"q{i:03d}" for i in range(140)]


def make_rows(hits, accepted=0, errors=(), web_failures=()):
    """106 respondibles, con los primeros ``hits`` aciertos, y 34 que no lo son."""
    rows = []
    for index, question_id in enumerate(IDS):
        has_answer = index < 106
        answered = index < hits if has_answer else index - 106 < accepted
        n_results = 0 if question_id in web_failures else 3
        rows.append({
            "question_id": question_id, "has_answer": has_answer,
            "reference": "yes" if has_answer else "",
            "prediction": None if question_id in errors else "yes" if answered else "",
            "error": "RuntimeError()" if question_id in errors else None,
            "llm_calls": 1, "input_tokens": 10, "output_tokens": 1, "web_searches": 1,
            # Fallo que viene de la caché: no se cuenta en web_failed_searches.
            "web_failed_searches": 0,
            "retrievals": [{"web_searches": [{"n_results": n_results, "from_cache": True}]}],
        })
    return rows


@pytest.fixture
def save_run(tmp_path):
    def save(name, rows, status="completed", **config):
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "experiment_config.json").write_text(
            json.dumps({"model": name, "run_status": status, **config}), encoding="utf-8"
        )
        (run_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
        return run_dir

    return save


def run(model, rows):
    return {"model": model, "rows": rows}


def test_the_interval_level_is_a_parameter_and_95_is_the_default():
    differences = [1] * 7 + [-1] + [0] * 62

    assert bootstrap_interval(differences) == bootstrap_interval(differences, 95)
    low, high = bootstrap_interval(differences)
    wide_low, wide_high = bootstrap_interval(differences, 97.5)
    assert wide_low < low < high < wide_high


@pytest.mark.parametrize(("hits", "accepted", "expected"), [
    (70, 3, True),    # Mejora clara y 1 falso aceptado más.
    (70, 4, False),   # Añade 2 falsos aceptados.
    (51, 2, False),   # Gana 1 pregunta: el intervalo llega a 0.
])
def test_criterion_needs_both_conditions(hits, accepted, expected):
    result = module.evaluate_pair(
        make_rows(50, accepted=2), make_rows(hits, accepted), module.PRIMARY_LEVEL
    )

    assert (result["n_answerable"], result["n_unanswerable"]) == (106, 34)
    assert module.meets_criterion(result) is expected


def test_the_model_with_more_hits_is_chosen_only_if_it_passes():
    reference = run("old", make_rows(50))
    good, better = run("good", make_rows(70)), run("better", make_rows(80))
    risky = run("risky", make_rows(90, accepted=5))

    assert module.choose_model(reference, [good, better, risky]) == ["better"]
    assert module.choose_model(reference, [risky]) == ["old"]
    tied = run("tied", make_rows(70))
    assert module.choose_model(reference, [good, tied]) == ["good", "tied"]


def test_questions_with_error_count_against_the_model(save_run):
    # q000 es respondible y q139 no lo es.
    loaded = module.load_run(
        save_run("run", make_rows(50, errors=("q000", "q139"))), IDS
    )
    result = module.evaluate_pair(make_rows(50), loaded["rows"], 95)

    assert result["losses"] == ["q000"]
    assert result["extra_false_accepts"] == 1


def test_questions_are_paired_by_id_and_all_are_required(save_run):
    rows = make_rows(50)

    assert module.load_run(save_run("reversed", rows[::-1]), IDS)["rows"] == rows
    for name, wrong in (("missing", rows[:-1]), ("repeated", [*rows[:-1], rows[0]])):
        with pytest.raises(ValueError, match="140 preguntas"):
            module.load_run(save_run(name, wrong), IDS)
    with pytest.raises(ValueError, match="no es una pasada completa"):
        module.load_run(save_run("invalid", rows, status="invalid"), IDS)


def test_web_failures_in_either_run_are_removed_from_both():
    old, new = module.without_web_failures(
        make_rows(50, web_failures=("q001",)), make_rows(60, web_failures=("q002",))
    )

    assert [row["question_id"] for row in old] == [row["question_id"] for row in new]
    assert len(old) == 138
    assert {"q001", "q002"}.isdisjoint(row["question_id"] for row in old)


def test_main_reports_the_decision_and_warns(save_run, monkeypatch, tmp_path, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(IDS), encoding="utf-8")
    monkeypatch.setattr(module, "QUESTION_IDS", ids)
    old = save_run("old", make_rows(50), max_length=4096)
    new = save_run("new", make_rows(80, errors=("q139",)), max_length=2048)
    monkeypatch.setattr(
        sys, "argv", ["script", "--multi", str(old), str(new), "--single", str(old)]
    )

    module.main()

    output = capsys.readouterr().out
    assert "MODELO SEGÚN EL CRITERIO: new" in output
    assert "AVISO: 1 preguntas con error: ['q139']" in output
    assert "AVISO: ajustes distintos: max_length" in output
    assert "SECUNDARIA: [old] menos [old]" in output
