"""Pruebas del guardado, las métricas y la parada por fallo de la web. Sin red."""
import json
from types import SimpleNamespace

import pytest

from scripts.agents.run_outputs import (
    check_output_dir,
    describe_packages,
    run_evaluation,
    summarize_abstention,
)
from scripts.agents.run_single_agent import SingleContextRetriever
from src.agents.single_agent import SingleAgent
from src.retrieval.web_search_recorder import (
    MAX_CONSECUTIVE_FAILURES,
    WebSearchOutage,
    WebSearchRecorder,
)

FOUND = [{"title": "t", "body": "b", "href": "u"}]


class FakeLLM:
    def reset_usage(self):
        self.calls = 0

    def usage(self):
        return {"llm_calls": self.calls, "input_tokens": 1, "output_tokens": 1}

    def generate(self, question, context, system_prompt):
        self.calls += 1
        return "answer"


def make_samples(n, has_answer=True):
    return [
        {
            "question_id": f"q{i:03d}", "question": f"question {i}", "answer": "answer",
            "has_answer": has_answer,
        }
        for i in range(n)
    ]


def read(output_dir, name):
    return json.loads((output_dir / name).read_text(encoding="utf-8"))


def read_lines(output_dir):
    text = (output_dir / "predictions.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def make_web_retriever(search, cache_path=None):
    """Imita a WebRetriever, que captura los errores y devuelve vacío."""
    recorder = WebSearchRecorder(search, cache_path)

    def retrieve(question):
        try:
            results = recorder(question)
        except Exception:
            results = []
        return {"context": "text" if results else "", "context_id": "u"}

    return SingleContextRetriever(SimpleNamespace(retrieve=retrieve), recorder)


def failing_search(query):
    raise RuntimeError("offline")


def test_config_and_finished_rows_are_on_disk_during_the_run(tmp_path):
    seen = []

    def answer(question):
        config = read(tmp_path, "experiment_config.json")
        seen.append((config["run_status"], len(read_lines(tmp_path))))
        return {"prediction": "answer"}

    run_evaluation(make_samples(3), answer, FakeLLM(), None, tmp_path, {"seed": 42})

    assert seen == [("running", 0), ("running", 1), ("running", 2)]
    assert read(tmp_path, "experiment_config.json") == {
        "seed": 42, "run_status": "completed",
    }
    assert read(tmp_path, "predictions.json") == read_lines(tmp_path)


def test_interrupted_run_keeps_the_finished_questions(tmp_path):
    def answer(question):
        if question == "question 1":
            raise KeyboardInterrupt
        return {"prediction": "answer"}

    with pytest.raises(KeyboardInterrupt):
        run_evaluation(make_samples(3), answer, FakeLLM(), None, tmp_path, {})

    assert [row["question_id"] for row in read_lines(tmp_path)] == ["q000"]
    assert read(tmp_path, "experiment_config.json")["run_status"] == "running"


def test_question_with_error_is_reported_and_is_not_an_abstention(tmp_path):
    def answer(question):
        if question == "question 1":
            raise RuntimeError("out of memory")
        return {"prediction": "answer"}

    metrics = run_evaluation(make_samples(3), answer, FakeLLM(), None, tmp_path, {})

    row = read(tmp_path, "predictions.json")[1]
    assert (row["prediction"], row["error"]) == (None, "RuntimeError('out of memory')")
    assert metrics["errors"]["count"] == 1
    assert metrics["errors"]["question_ids"] == ["q001"]
    assert metrics["overall"]["total_evaluated"] == 2
    assert metrics["abstention"]["undue_abstentions"]["count"] == 0
    assert metrics["run"]["valid"] is True


def test_run_where_every_question_fails_still_writes_metrics(tmp_path):
    def answer(question):
        raise RuntimeError("broken")

    metrics = run_evaluation(make_samples(2), answer, FakeLLM(), None, tmp_path, {})
    assert metrics["errors"]["count"] == 2
    assert metrics["cost"] == {}


@pytest.mark.parametrize("name", ["predictions.jsonl", "metrics.json"])
def test_previous_results_are_never_overwritten(tmp_path, name):
    (tmp_path / name).write_text("previous", encoding="utf-8")

    with pytest.raises(FileExistsError, match="ya tiene resultados"):
        run_evaluation(make_samples(1), None, FakeLLM(), None, tmp_path, {})
    assert [path.name for path in tmp_path.iterdir()] == [name]


def test_new_or_empty_output_dir_is_accepted(tmp_path):
    check_output_dir(tmp_path)
    check_output_dir(tmp_path / "missing")


def test_abstention_metrics_have_count_and_denominator():
    rows = [
        {"has_answer": True, "prediction": "a"},
        {"has_answer": True, "prediction": "b"},
        {"has_answer": True, "prediction": ""},
        {"has_answer": False, "prediction": " "},
        {"has_answer": False, "prediction": "c"},
    ]
    assert summarize_abstention(rows) == {
        "coverage": {"count": 3, "total": 5, "percent": 60.0},
        "correct_abstentions": {"count": 1, "total": 2, "percent": 50.0},
        "undue_abstentions": {"count": 1, "total": 3, "percent": 33.33},
        "false_accepts": {"count": 1, "total": 2, "percent": 50.0},
    }
    assert summarize_abstention([])["coverage"]["percent"] is None


def test_web_failures_name_the_affected_questions(tmp_path):
    def search(query):
        return [] if query == "question 1" else FOUND

    retriever = make_web_retriever(search)
    agent = SingleAgent(FakeLLM(), retriever, "prompt")
    agent.llm.reset_usage()
    metrics = run_evaluation(
        make_samples(3), lambda q: {"prediction": agent.run(q).answer},
        agent.llm, retriever, tmp_path, {},
    )

    failures = metrics["web_failures"]
    assert failures["affected_question_ids"] == ["q001"]
    assert failures["live_searches_without_results_or_with_error"] == {
        "count": 1, "total": 3, "percent": 33.33,
    }


def test_run_is_cancelled_after_ten_failures_in_a_row(tmp_path):
    retriever = make_web_retriever(failing_search)
    agent = SingleAgent(FakeLLM(), retriever, "prompt")

    with pytest.raises(SystemExit, match="PASADA ANULADA"):
        run_evaluation(
            make_samples(15), lambda q: {"prediction": agent.run(q).answer},
            agent.llm, retriever, tmp_path, {},
        )

    rows, metrics = read(tmp_path, "predictions.json"), read(tmp_path, "metrics.json")
    assert len(rows) == len(read_lines(tmp_path)) == MAX_CONSECUTIVE_FAILURES == 10
    assert rows[-1]["error"] and rows[-1]["web_failed_searches"] == 1
    assert metrics["run"]["valid"] is False
    assert metrics["run"]["processed_questions"] == 10
    assert read(tmp_path, "experiment_config.json")["run_status"] == "invalid"


def test_multi_agent_stops_in_the_middle_of_a_question():
    pytest.importorskip("langgraph")
    from src.agents.multi_agent import MultiAgentPipeline

    class PlanLLM:
        def generate(self, **kwargs):
            return json.dumps({"information_needs": ["q"], "steps": ["q"]})

    retriever = make_web_retriever(failing_search)
    retriever.web_search.consecutive_failures = MAX_CONSECUTIVE_FAILURES - 1

    with pytest.raises(WebSearchOutage):
        MultiAgentPipeline(PlanLLM(), retriever).run("q")


def test_cache_hits_neither_count_nor_reset_the_streak(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps({"cached": {"network_seconds": 1, "results": FOUND}}),
        encoding="utf-8",
    )
    retriever = make_web_retriever(failing_search, cache)

    for i in range(MAX_CONSECUTIVE_FAILURES - 1):
        retriever.retrieve(f"live {i}")
        retriever.retrieve("cached")
    assert retriever.web_search.consecutive_failures == MAX_CONSECUTIVE_FAILURES - 1
    with pytest.raises(WebSearchOutage):
        retriever.retrieve("last live")


def test_a_live_success_resets_the_streak():
    answers = iter([[]] * 9 + [FOUND] + [[]] * 9)
    retriever = make_web_retriever(lambda query: next(answers))

    for i in range(19):
        retriever.retrieve(f"q{i}")
    assert retriever.web_search.consecutive_failures == 9


def test_missing_package_has_no_version(monkeypatch):
    monkeypatch.setattr(
        "scripts.agents.run_outputs.PACKAGES", ("torch", "not-a-real-package")
    )
    versions = describe_packages()
    assert versions["torch"] and versions["not-a-real-package"] is None
