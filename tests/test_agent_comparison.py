"""Pruebas de la caché web de train, el registro de evidencias y la carga en 4 bits.

No usan red ni GPU: el buscador y los modelos son falsos.
"""
import importlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.agents import run_single_agent
from scripts.agents.run_single_agent import (
    SingleContextRetriever,
    build_retriever,
    check_web_cache,
    describe_code_version,
    describe_model,
)
from scripts.experiments import infer_and_evaluate
from src.retrieval.v2.web_retriever import WebRetriever
from src.retrieval.v3.fallback_retriever import FallbackRetriever
from src.retrieval.web_search_recorder import WebSearchRecorder

QUERY = "Who discovered penicillin?"
LIVE = [{"title": "Live", "body": "live " * 10, "href": "live-url"}]
CACHED = [{"title": "Cached", "body": "cached " * 10, "href": "cached-url"}]


class FakeSearch:
    """Buscador que cuenta las consultas en vivo."""

    def __init__(self, results=LIVE, error=None):
        self.results, self.error, self.queries = results, error, []

    def __call__(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.results


class FakeEmbedder:
    def encode(self, texts):
        return torch.tensor([[1.0, 0.0]] * len(texts))


@pytest.fixture
def cache_path(tmp_path):
    """Caché que ya contiene un resultado para la consulta."""
    path = tmp_path / "web_cache.json"
    path.write_text(
        json.dumps({QUERY: {"network_seconds": 1.5, "results": CACHED}}),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def fallback_v3(monkeypatch):
    """fallback_v3 real sin evidencia local y con el buscador falso."""
    web = WebRetriever(embedder=FakeEmbedder())
    web.search = FakeSearch()
    local = SimpleNamespace(search=lambda question, top_k: [], embedder=None)
    retriever = FallbackRetriever(
        None, None, local_retriever=local, web_retriever=web
    )
    monkeypatch.setattr(
        "src.training.finetuning.create_retriever", lambda *args: retriever
    )
    return web.search


def test_cache_is_shared_between_runs(tmp_path):
    path = tmp_path / "new" / "web_cache.json"
    first, second = FakeSearch(), FakeSearch()

    WebSearchRecorder(first, path)(QUERY)
    recorder = WebSearchRecorder(second, path)

    assert recorder(QUERY) == LIVE
    assert (first.queries, second.queries) == ([QUERY], [])
    assert recorder.take_events()[0]["from_cache"] is True
    assert recorder.take_events() == []


@pytest.mark.parametrize("search", [
    FakeSearch(error=RuntimeError("offline")), FakeSearch(results=[]),
])
def test_failed_or_empty_searches_are_not_cached(tmp_path, search):
    path = tmp_path / "web_cache.json"
    recorder = WebSearchRecorder(search, path)

    for _ in range(2):
        try:
            recorder(QUERY)
        except RuntimeError:
            pass

    assert len(search.queries) == 2
    assert not path.exists()
    assert not any(event["from_cache"] for event in recorder.events)


@pytest.mark.parametrize(("first", "error"), [
    (FakeSearch(results=[]), None),
    (FakeSearch(error=RuntimeError("offline")), "RuntimeError('offline')"),
])
def test_failures_are_replayed_when_requested(tmp_path, first, error):
    path = tmp_path / "web_cache.json"
    second = FakeSearch()
    recorder = WebSearchRecorder(first, path, cache_failures=True)

    def run(search):
        """Devuelve los resultados, o None si la búsqueda lanza un error."""
        try:
            return search(QUERY)
        except RuntimeError:
            return None

    original = run(recorder)
    replayer = WebSearchRecorder(second, path, cache_failures=True)
    replayed = run(replayer)

    assert original == replayed == (None if error else [])
    assert second.queries == []
    # Un fallo reproducido no cuenta para anular la pasada.
    assert (recorder.consecutive_failures, replayer.consecutive_failures) == (1, 0)
    live_event, cached_event = recorder.events[0], replayer.events[0]
    assert cached_event == {**live_event, "from_cache": True}
    assert cached_event["error"] == error


def test_retriever_gets_the_same_empty_result_from_a_replayed_error(
    fallback_v3, tmp_path
):
    path = tmp_path / "web_cache.json"
    fallback_v3.error = RuntimeError("offline")
    live = build_retriever("fallback_v3", None, None, path, True).retrieve(QUERY)
    fallback_v3.error = None
    retriever = build_retriever("fallback_v3", None, None, path, True)

    assert retriever.retrieve(QUERY) == live
    assert fallback_v3.queries == [QUERY]
    usage = retriever.usage()
    assert (usage["web_cache_hits"], usage["web_failed_searches"]) == (1, 0)


def test_retriever_reads_cache_only_when_requested(fallback_v3, cache_path):
    result = build_retriever("fallback_v3", None, None, cache_path).retrieve(QUERY)

    assert result["context_id"] == "cached-url"
    assert fallback_v3.queries == []


def test_test_split_searches_live_even_if_a_cache_exists(fallback_v3, cache_path):
    before = cache_path.read_text(encoding="utf-8")
    retriever = build_retriever("fallback_v3", None, None)

    for _ in range(2):
        assert retriever.retrieve(QUERY)["context_id"] == "live-url"

    # Ni siquiera se reutiliza la búsqueda repetida dentro de la ejecución.
    assert fallback_v3.queries == [QUERY, QUERY]
    assert retriever.usage()["web_cache_hits"] == 0
    assert cache_path.read_text(encoding="utf-8") == before


def test_web_cache_is_rejected_outside_train(cache_path):
    check_web_cache("train", cache_path)
    check_web_cache("test", None)
    with pytest.raises(ValueError, match="en vivo"):
        check_web_cache("test", cache_path)


@pytest.mark.parametrize("script", [
    "run_single_agent", "run_single_agent_langgraph", "run_multi_agent",
])
def test_scripts_fail_before_loading_anything_with_cache_in_test(
    script, monkeypatch, cache_path, tmp_path
):
    if script != "run_single_agent":
        pytest.importorskip("langgraph")
    module = importlib.import_module(f"scripts.agents.{script}")
    sample = {"question": "q?", "answer": "a", "has_answer": True}
    monkeypatch.setattr(module, "load_splits", lambda *args: ([sample], [sample]))

    def must_not_run(*args, **kwargs):
        raise AssertionError("No se debe cargar nada")

    monkeypatch.setattr(module, "build_retriever", must_not_run)
    monkeypatch.setattr(module, "load_model", must_not_run)
    index = tmp_path / "index.pt"
    index.touch()
    monkeypatch.setattr(sys, "argv", [
        script, "--device", "cpu", "--context-index", str(index),
        "--web-cache", str(cache_path), "--output-dir", str(tmp_path / "out"),
    ])

    with pytest.raises(ValueError, match="solo se puede usar con preguntas de train"):
        module.main()
    assert not (tmp_path / "out").exists()


def test_cache_needs_a_retriever_that_searches_the_web(monkeypatch, cache_path):
    monkeypatch.setattr(
        "src.training.finetuning.create_retriever", lambda *args: SimpleNamespace()
    )
    with pytest.raises(ValueError, match="no busca en la web"):
        build_retriever("bm25", None, None, cache_path)


def test_every_retrieval_is_logged_and_reset(fallback_v3):
    fallback_v3.error = RuntimeError("offline")
    retriever = build_retriever("fallback_v3", None, None)
    assert retriever.retrieve(QUERY)["context"] == ""
    fallback_v3.error = None
    retriever.retrieve(QUERY)
    usage = retriever.usage()

    failed, found = usage["retrievals"]
    # Un fallo de red queda visible: sin esto parecería una abstención normal.
    assert "offline" in failed["web_searches"][0]["error"]
    assert (usage["web_searches"], usage["web_failed_searches"]) == (2, 1)
    assert found["source"] == "web"
    assert "live live" in found["context"]

    retriever.reset_usage()
    assert retriever.usage()["retrievals"] == []
    assert len(usage["retrievals"]) == 2


def test_cached_time_is_reported_apart(fallback_v3, cache_path):
    retriever = build_retriever("fallback_v3", None, None, cache_path)
    retriever.retrieve(QUERY)
    usage = retriever.usage()

    assert (usage["network_seconds"], usage["cache_saved_seconds"]) == (0, 1.5)


def test_log_works_without_web():
    local = SimpleNamespace(
        retrieve=lambda question: {"context": "c", "context_id": "1", "source": "gold"}
    )
    retriever = SingleContextRetriever(local)
    retriever.retrieve("q")
    assert retriever.usage()["retrievals"][0]["context"] == "c"
    assert retriever.usage()["web_searches"] == 0


class FakeLoadedModel:
    def __init__(self):
        self.moved = False

    def to(self, device):
        self.moved = True

    def eval(self):
        pass


@pytest.fixture
def fake_transformers(monkeypatch):
    """Sustituye la carga real y guarda los argumentos recibidos."""
    # processing_utils, al cargarse, sustituye el módulo transformers por otro. Se
    # carga antes para poner los falsos en el que usará load_model.
    importlib.import_module("transformers.processing_utils")
    transformers = importlib.import_module("transformers")
    calls = {}

    def load(name, **kwargs):
        calls.update(kwargs)
        calls["model"] = FakeLoadedModel()
        return calls["model"]

    fakes = {
        "AutoConfig": SimpleNamespace(is_encoder_decoder=False),
        "AutoTokenizer": SimpleNamespace(pad_token_id=0),
    }
    for name, value in fakes.items():
        monkeypatch.setattr(
            transformers, name,
            SimpleNamespace(from_pretrained=lambda _, value=value: value),
        )
    monkeypatch.setattr(
        transformers, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=load)
    )
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    return calls


def test_4bit_is_off_by_default(fake_transformers):
    infer_and_evaluate.load_model("m", None, torch.device("cuda"))

    assert "quantization_config" not in fake_transformers
    assert fake_transformers["torch_dtype"] == torch.float16
    assert fake_transformers["model"].moved


def test_4bit_uses_the_project_nf4_configuration(fake_transformers, monkeypatch):
    infer_and_evaluate.load_model("m", None, torch.device("cuda"), True)
    config = fake_transformers["quantization_config"]

    assert config.load_in_4bit and config.bnb_4bit_use_double_quant
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert not fake_transformers["model"].moved

    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache",
        lambda *args: "hub/models--org--m/snapshots/abc/config.json",
    )
    model = SimpleNamespace(config=SimpleNamespace(quantization_config=config))
    description = describe_model(model, "org/m", True)
    assert description["model_revision"] == "abc"
    assert description["quantization"]["quant_type"] == "nf4"
    assert describe_model(model, "org/m", False)["quantization"] is None


def test_4bit_without_cuda_fails(fake_transformers):
    with pytest.raises(ValueError, match="CUDA"):
        infer_and_evaluate.load_model("m", None, torch.device("cpu"), True)


@pytest.mark.parametrize(("status", "expected"), [("", False), (" M a.py", True)])
def test_code_version_reports_uncommitted_changes(monkeypatch, status, expected):
    def fake_run(command, **kwargs):
        return SimpleNamespace(stdout=status if "status" in command else "abc123\n")

    monkeypatch.setattr(run_single_agent.subprocess, "run", fake_run)
    assert describe_code_version() == {
        "git_commit": "abc123", "git_uncommitted_changes": expected,
    }


@pytest.mark.parametrize("error", [
    FileNotFoundError("git"), subprocess.CalledProcessError(128, "git"),
])
def test_code_version_is_null_without_git(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(run_single_agent.subprocess, "run", fail)
    assert describe_code_version() == {
        "git_commit": None, "git_uncommitted_changes": None,
    }


def test_question_ids_are_positions_in_the_questions_file(temp_json):
    questions = temp_json("q.json", [
        {"question": f"question {i}?", "answer": "a"} for i in range(10)
    ])
    train, test = run_single_agent.load_splits(
        questions, temp_json("c.json", []), 0.2, 42
    )

    assert (len(train), len(test)) == (8, 2)
    for item in train + test:
        assert item["question"] == f"question {int(item['question_id'][1:])}?"
