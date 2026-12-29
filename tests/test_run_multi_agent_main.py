"""Prueba main() de run_multi_agent.py con modelo y recuperador falsos."""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from scripts.agents import run_multi_agent  # noqa: E402
from scripts.agents.run_single_agent import select_evaluation_data  # noqa: E402
from src.agents.multi_agent.pipeline import SYNTHESIZER_PROMPT  # noqa: E402

TRAIN = [
    {
        "question_id": f"q{i:03d}", "question": f"question {i}?", "answer": "answer",
        "context": "text", "has_answer": i % 5 != 0, "has_context": True,
    }
    for i in range(40)
]
FLOW_DEFAULTS = {
    "extractor_passages": 1, "accept_repeated_draft": False, "skip_step_definer": False,
    "skip_planner": False, "skip_validator": False,
}
TEST = [{**TRAIN[1], "question_id": "q900", "question": "test question?"}]


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Ejecuta main() y devuelve lo que recibe cada componente."""
    received = {}

    def build_retriever(name, index, device, web_cache, cache_failures):
        received.update(web_cache=web_cache, cache_failures=cache_failures)

    def build_pipeline(llm, retriever, **options):
        received["prompt"] = options["synthesizer_prompt"]
        received["options"] = options

    def run_evaluation(samples, answer, llm, retriever, output_dir, config):
        received.update(samples=samples, config=config)

    replacements = {
        "load_splits": lambda *args: (TRAIN, TEST),
        "load_model": lambda *args: (SimpleNamespace(), SimpleNamespace()),
        "describe_model": lambda *args: {},
        "describe_code_version": dict,
        "build_retriever": build_retriever,
        "MultiAgentPipeline": build_pipeline,
        "run_evaluation": run_evaluation,
    }
    for name, value in replacements.items():
        monkeypatch.setattr(run_multi_agent, name, value)
    index = tmp_path / "index.pt"
    index.touch()

    def run(*options):
        monkeypatch.setattr(sys, "argv", [
            "run_multi_agent.py", "--device", "cpu", "--context-index", str(index),
            "--output-dir", str(tmp_path / "out"), *options,
        ])
        run_multi_agent.main()
        return received

    return run


def test_new_options_are_off_by_default(run_main):
    received = run_main()

    assert received["samples"] == TEST
    assert received["prompt"] == SYNTHESIZER_PROMPT
    assert (received["web_cache"], received["cache_failures"]) == (None, False)
    for name, value in FLOW_DEFAULTS.items():
        assert received["options"][name] == received["config"][name] == value


def test_new_options_reach_their_destination(run_main, tmp_path):
    cache = tmp_path / "cache.json"
    received = run_main(
        "--pilot-train-examples", "15", "--skip-train-examples", "15",
        "--web-cache", str(cache), "--cache-web-failures", "--short-synthesizer",
    )

    short_prompt = run_multi_agent.build_short_synthesizer_prompt(TRAIN, 42)
    _, expected = select_evaluation_data(TRAIN, TEST, 15, 42, 15)
    _, previous = select_evaluation_data(TRAIN, TEST, 15, 42)
    assert received["samples"] == expected != previous
    assert received["prompt"] == short_prompt != SYNTHESIZER_PROMPT
    assert received["config"]["synthesizer_prompt"] == short_prompt
    assert (received["web_cache"], received["cache_failures"]) == (cache, True)


@pytest.mark.parametrize(("options", "changed"), [
    (["--extractor-passages", "3"], {"extractor_passages": 3}),
    (["--accept-repeated-draft"], {"accept_repeated_draft": True}),
    (["--skip-step-definer"], {"skip_step_definer": True}),
    (["--skip-planner"], {"skip_planner": True}),
    (["--skip-validator"], {"skip_validator": True}),
])
def test_flow_options_are_independent_and_saved(run_main, options, changed):
    received = run_main(*options)

    for name, value in {**FLOW_DEFAULTS, **changed}.items():
        assert received["options"][name] == received["config"][name] == value


@pytest.mark.parametrize(("options", "architecture", "roles"), [
    ([], "five", ["planner", "step_definer", "extractor", "synthesizer", "validator"]),
    (["--skip-planner"], "three", ["extractor", "synthesizer", "validator"]),
    (["--skip-validator"], "four",
     ["planner", "step_definer", "extractor", "synthesizer"]),
    (["--skip-planner", "--skip-validator"], "two", ["extractor", "synthesizer"]),
])
def test_config_describes_the_agents_that_remain(run_main, options, architecture, roles):
    config = run_main(*options)["config"]

    assert config["architecture"] == f"{architecture}_autonomous_agents_langgraph"
    assert config["roles"] == roles


@pytest.mark.parametrize(("options", "message"), [
    (["--skip-validator", "--accept-repeated-draft"], "necesita el Validator"),
    (["--extractor-passages", "3", "--retriever", "bm25"], "necesita fallback_v3"),
    (["--web-cache", "cache.json"], "solo se puede usar con preguntas de train"),
    (["--pilot-train-examples", "15", "--cache-web-failures"], "necesita --web-cache"),
])
def test_wrong_options_are_rejected(run_main, options, message):
    with pytest.raises(ValueError, match=message):
        run_main(*options)
