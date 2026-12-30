"""Pruebas de --train-question-ids y de la lista de la medición. Sin red ni GPU."""
import json
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from scripts.agents import (  # noqa: E402
    run_multi_agent,
    run_single_agent,
    run_single_agent_langgraph,
)
from scripts.agents.run_outputs import build_metrics  # noqa: E402
from scripts.agents.run_single_agent import (  # noqa: E402
    ROOT,
    load_splits,
    read_question_ids,
    sample_few_shot_examples,
    select_evaluation_data,
)

TRAIN = [
    {
        "question_id": f"q{i:03d}", "question": f"question number {i}?",
        "answer": "answer", "context": "text", "has_answer": i % 5 != 0,
        "has_context": True,
    }
    for i in range(20)
]
TEST = [{**TRAIN[1], "question_id": "q900", "question": "test question?"}]
EXAMPLES = [item["question_id"] for item in sample_few_shot_examples(TRAIN, 4, 42)]
FREE = [item["question_id"] for item in TRAIN if item["question_id"] not in EXAMPLES]


@pytest.mark.parametrize(
    "module", [run_multi_agent, run_single_agent, run_single_agent_langgraph]
)
def test_the_scripts_evaluate_the_list_in_its_order(module, monkeypatch, tmp_path):
    received = {}

    def run_evaluation(samples, answer, llm, retriever, output_dir, config):
        received.update(samples=samples, config=config)

    for name, value in {
        "load_splits": lambda *args: (TRAIN, TEST),
        "load_model": lambda *args: (SimpleNamespace(), SimpleNamespace()),
        "describe_model": lambda *args: {},
        "describe_code_version": dict,
        "build_retriever": lambda *args: None,
        "run_evaluation": run_evaluation,
    }.items():
        monkeypatch.setattr(module, name, value)
    index = tmp_path / "index.pt"
    index.touch()
    ids = [FREE[5], FREE[0], FREE[3]]
    path = tmp_path / "ids.txt"
    path.write_text(f"# nota\n{ids[0]}\n\n{ids[1]}  # otra\n{ids[2]}\n", encoding="utf-8")
    # La caché web se admite porque son preguntas de train.
    monkeypatch.setattr(sys, "argv", [
        "script", "--device", "cpu", "--context-index", str(index),
        "--output-dir", str(tmp_path / "out"), "--train-question-ids", str(path),
        "--web-cache", str(tmp_path / "cache.json"),
    ])

    module.main()

    assert [item["question_id"] for item in received["samples"]] == ids
    assert received["config"]["evaluated_split"] == "train"
    assert received["config"]["train_question_ids"] == path
    assert received["config"]["question_ids"] == ids


@pytest.mark.parametrize(("ids", "message"), [
    ([], "vacía"),
    ([FREE[0], FREE[1], FREE[0]], f"repetidos: \\['{FREE[0]}'\\]"),
    ([FREE[0], "q999"], r"inexistentes: \['q999'\]"),
    ([FREE[0], "q900"], r"de test: \['q900'\]"),
    ([FREE[0], EXAMPLES[0]], f"few-shot: \\['{EXAMPLES[0]}'\\]"),
])
def test_wrong_lists_are_rejected(ids, message):
    with pytest.raises(ValueError, match=message):
        select_evaluation_data(TRAIN, TEST, 0, question_ids=ids)


@pytest.mark.parametrize(("pilot", "skip"), [(5, 0), (0, 5), (5, 5)])
def test_the_list_cannot_be_combined_with_other_selections(pilot, skip):
    with pytest.raises(ValueError, match="no se puede combinar"):
        select_evaluation_data(TRAIN, TEST, pilot, 42, skip, [FREE[0]])


def test_without_list_the_selection_does_not_change():
    assert read_question_ids(None) is None
    assert select_evaluation_data(TRAIN, TEST, 0) == ("test", TEST)


def test_measurement_list_has_the_documented_questions():
    train, test = load_splits(
        ROOT / "data" / "questions_train.json", ROOT / "data" / "contexts.json", 0.2, 42
    )
    ids = read_question_ids(ROOT / "configs" / "train_question_ids_t004.txt")
    _, selected = select_evaluation_data(train, test, 0, 42, question_ids=ids)

    _, first = select_evaluation_data(train, test, 100, 42)
    _, second = select_evaluation_data(train, test, 70, 42, 100)
    used = first + second
    excluded = used + sample_few_shot_examples(train, 4, 42)
    unused = [item for item in train if item not in excluded]
    reused = [item for item in used if not item["has_answer"]]
    assert (len(unused), len(reused)) == (106, 34)
    assert all(item["has_answer"] for item in unused)
    assert selected == unused + reused


def test_metrics_separate_answerable_and_unanswerable():
    def row(question_id, prediction, reference):
        return {
            "question_id": question_id, "prediction": prediction,
            "reference": reference, "has_answer": bool(reference), "error": None,
            "llm_calls": 1, "input_tokens": 1, "output_tokens": 1,
            "latency_seconds": 1.0,
        }

    metrics = json.loads(json.dumps(build_metrics([
        row("q1", "yes", "yes"), row("q2", "", "yes"),
        row("q3", "", ""), row("q4", "", ""), row("q5", "wrong", ""),
    ], 5, None)))

    groups = {
        name: (metrics[name]["total_evaluated"], metrics[name]["exact_match"])
        for name in ("overall", "answerable", "unanswerable")
    }
    assert groups == {
        "overall": (5, 60.0), "answerable": (2, 50.0), "unanswerable": (3, 66.67),
    }
    assert metrics["abstention"]["undue_abstentions"]["total"] == 2
    assert metrics["abstention"]["false_accepts"] == {
        "count": 1, "total": 3, "percent": 33.33,
    }
