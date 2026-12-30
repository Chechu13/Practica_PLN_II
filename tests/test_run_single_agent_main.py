"""Prueba main() de run_single_agent.py con modelo y recuperador falsos."""
import sys
from types import SimpleNamespace

import pytest

from scripts.agents import run_single_agent

TRAIN = [
    {
        "question_id": f"q{i:03d}", "question": f"question number {i}?",
        "answer": "answer", "context": "text", "has_answer": i % 5 != 0,
        "has_context": True,
    }
    for i in range(40)
]
TEST = [{**TRAIN[1], "question_id": "q900", "question": "test question?"}]
NEW_SAMPLE = ["--pilot-train-examples", "15", "--skip-train-examples", "15"]


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Ejecuta el main() del script indicado y devuelve lo que recibe."""
    index = tmp_path / "index.pt"
    index.touch()

    def run(module, *options):
        received = {}

        def build_retriever(name, index, device, web_cache, cache_failures):
            received.update(web_cache=web_cache, cache_failures=cache_failures)

        def run_evaluation(samples, answer, llm, retriever, output_dir, config):
            received.update(samples=samples, config=config)

        replacements = {
            "load_splits": lambda *args: (TRAIN, TEST),
            "load_model": lambda *args: (SimpleNamespace(), SimpleNamespace()),
            "describe_model": lambda *args: {},
            "describe_code_version": dict,
            "build_retriever": build_retriever,
            "run_evaluation": run_evaluation,
        }
        for name, value in replacements.items():
            monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(sys, "argv", [
            "script", "--device", "cpu", "--context-index", str(index),
            "--output-dir", str(tmp_path / "out"), *options,
        ])
        module.main()
        return received

    return run


def test_new_options_are_off_by_default(run_main):
    received = run_main(run_single_agent)

    assert received["samples"] == TEST
    assert (received["web_cache"], received["cache_failures"]) == (None, False)


def test_new_options_reach_their_destination(run_main, tmp_path):
    cache = tmp_path / "cache.json"
    received = run_main(
        run_single_agent, *NEW_SAMPLE, "--prompt-mode", "few-shot",
        "--web-cache", str(cache), "--cache-web-failures",
    )

    _, expected = run_single_agent.select_evaluation_data(TRAIN, TEST, 15, 42, 15)
    _, previous = run_single_agent.select_evaluation_data(TRAIN, TEST, 15, 42)
    assert received["samples"] == expected != previous
    assert (received["web_cache"], received["cache_failures"]) == (cache, True)
    assert received["config"]["skip_train_examples"] == 15


def test_both_scripts_choose_the_same_questions(run_main):
    pytest.importorskip("langgraph")
    from scripts.agents import run_multi_agent

    single = run_main(run_single_agent, *NEW_SAMPLE, "--prompt-mode", "few-shot")
    multi = run_main(run_multi_agent, *NEW_SAMPLE, "--short-synthesizer")

    assert single["samples"] == multi["samples"]


@pytest.mark.parametrize(("options", "message"), [
    (["--web-cache", "cache.json"], "solo se puede usar con preguntas de train"),
    (["--pilot-train-examples", "15", "--cache-web-failures"], "necesita --web-cache"),
    (["--skip-train-examples", "15"], "necesita --pilot-train-examples"),
])
def test_wrong_options_are_rejected(run_main, options, message):
    with pytest.raises(ValueError, match=message):
        run_main(run_single_agent, *options)
