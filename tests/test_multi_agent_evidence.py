"""Pruebas de que el Extractor no duplica evidencias. Modelo y retriever falsos."""
import json

import pytest

pytest.importorskip("langgraph")

from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402
from src.agents.multi_agent.pipeline import ExtractorAgent  # noqa: E402


class FakeLLM:
    """Devuelve respuestas en orden y guarda los pasajes que recibe."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.contexts = []

    def generate(self, question, context, system_prompt):
        self.contexts.append(context)
        answer = next(self.answers)
        return answer if isinstance(answer, str) else json.dumps(answer)


class FakeRetriever:
    """Devuelve el pasaje asociado a cada consulta."""

    def __init__(self, passages):
        self.passages = passages

    def retrieve(self, query):
        context_id = self.passages[query]
        return {"context": f"text of {context_id}", "context_id": context_id}


def assess(coverage, ids, next_query=""):
    return {"coverage": coverage, "relevant_ids": ids, "next_query": next_query}


def summary(evidence):
    return [(item["id"], item["context_id"]) for item in evidence]


def test_accepted_passage_is_not_added_again_in_the_next_attempt():
    llm = FakeLLM([
        assess("insufficient", ["C1"], "a again"),
        assess("sufficient", ["C1", "C2"]),
    ])
    retriever = FakeRetriever({"a": "p1", "a again": "p2"})

    result = ExtractorAgent(llm, retriever).run({"question": "q", "subtasks": ["a"]})

    assert summary(result["evidence"]) == [("C1", "p1"), ("C2", "p2")]


def test_one_passage_can_cover_two_subtasks_without_being_repeated():
    llm = FakeLLM([assess("sufficient", ["C1"]), assess("sufficient", ["C1"])])
    retriever = FakeRetriever({"a": "p1", "b": "p1"})

    result = ExtractorAgent(llm, retriever).run(
        {"question": "q", "subtasks": ["a", "b"]}
    )

    assert summary(result["evidence"]) == [("C1", "p1")]
    decisions = result["trace"][-1]["queries"]
    assert [item["task"] for item in decisions] == ["a", "b"]
    assert all(item["decision"]["coverage"] == "sufficient" for item in decisions)
    # El modelo ha visto el pasaje, una sola vez, también en la segunda subtarea.
    second_candidates = json.loads(llm.contexts[1])["candidate_passages"]
    assert [item["id"] for item in second_candidates] == ["C1"]


def test_validator_retry_keeps_ids_and_does_not_repeat_passages():
    llm = FakeLLM([
        {"information_needs": ["q"], "needs_multiple_steps": False},
        {"steps": ["q"]},
        assess("sufficient", ["C1"]),
        "draft",
        {"supported": False, "issues": [], "follow_up_queries": ["b", "c"]},
        assess("sufficient", ["C1"]),
        assess("sufficient", ["C1", "C2"]),
        "answer",
        {"supported": True, "issues": [], "follow_up_queries": []},
    ])
    retriever = FakeRetriever({"q": "p1", "b": "p1", "c": "p2"})

    result = MultiAgentPipeline(llm, retriever).run("q")

    assert result["answer"] == "answer"
    assert summary(result["evidence"]) == [("C1", "p1"), ("C2", "p2")]
    final_evidence = json.loads(llm.contexts[-1])["evidence"]
    assert summary(final_evidence) == [("C1", "p1"), ("C2", "p2")]


class FakeWebRetriever:
    """Devuelve, en orden, los pares (URL, texto) indicados."""

    def __init__(self, results):
        self.results = iter(results)

    def retrieve(self, query):
        url, text = next(self.results)
        return {"context": text, "context_id": url}


def test_same_url_with_another_fragment_is_kept():
    llm = FakeLLM([assess("sufficient", ["C1"]), assess("sufficient", ["C2"])])
    retriever = FakeWebRetriever([("url", "first part"), ("url", "second part")])

    result = ExtractorAgent(llm, retriever).run(
        {"question": "q", "subtasks": ["a", "b"]}
    )

    assert [(item["id"], item["context"]) for item in result["evidence"]] == [
        ("C1", "first part"), ("C2", "second part"),
    ]


def test_same_text_from_two_urls_is_not_repeated():
    llm = FakeLLM([assess("sufficient", ["C1"]), assess("sufficient", ["C1", "C2"])])
    retriever = FakeWebRetriever([("url 1", "same text"), ("url 2", " same text ")])

    result = ExtractorAgent(llm, retriever).run(
        {"question": "q", "subtasks": ["a", "b"]}
    )

    assert summary(result["evidence"]) == [("C1", "url 1")]
    second_candidates = json.loads(llm.contexts[1])["candidate_passages"]
    assert [item["id"] for item in second_candidates] == ["C1"]


@pytest.mark.parametrize(("validator_answer", "expected"), [
    ({"supported": True}, 0),
    ("not json", 1),
    # Es JSON, pero no la decisión pedida: un trozo de la entrada copiado.
    ('text {"id": "C1"} text', 1),
])
def test_invalid_json_is_counted_per_question(validator_answer, expected):
    answers = [
        {"information_needs": ["q"], "needs_multiple_steps": False},
        {"steps": ["q"]},
        assess("sufficient", ["C1"]),
        "answer",
        validator_answer,
    ]
    pipeline = MultiAgentPipeline(FakeLLM(answers * 2), FakeRetriever({"q": "p1"}))

    # La segunda pregunta no arrastra el recuento de la primera.
    assert [pipeline.run("q")["invalid_json_calls"] for _ in range(2)] == [expected] * 2
