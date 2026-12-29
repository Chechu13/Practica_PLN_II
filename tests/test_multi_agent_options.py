"""Pruebas de las opciones del flujo multiagente.

Modelos y buscadores falsos, sin red ni GPU.
"""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from scripts.agents.run_outputs import run_evaluation  # noqa: E402
from scripts.agents.run_single_agent import SingleContextRetriever  # noqa: E402
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402
from src.agents.multi_agent.pipeline import ExtractorAgent  # noqa: E402
from src.retrieval.v3.fallback_retriever import FallbackRetriever  # noqa: E402

QUESTION = "Where is the tower?"
FOLLOW_UP = "tower location"
PLAN = {"information_needs": [QUESTION], "needs_multiple_steps": False}
TWO_STEPS = {"information_needs": ["a", "b"], "needs_multiple_steps": True}
REJECTED = {"supported": False, "issues": ["no"], "follow_up_queries": [FOLLOW_UP]}
APPROVED = {"supported": True, "issues": [], "follow_up_queries": []}
ROLES = {
    "Planner": "planner", "Step Definer": "step_definer",
    "evidence assessment": "extractor", "Synthesizer": "synthesizer",
    "Validator": "validator",
}


def assess(*ids, coverage="sufficient", next_query=""):
    return {"coverage": coverage, "relevant_ids": list(ids), "next_query": next_query}


class FakeLLM:
    """Devuelve, en orden, las respuestas de cada agente y anota las llamadas."""

    def __init__(self, **answers):
        self.answers = {role: iter(items) for role, items in answers.items()}
        self.calls = []
        self.contexts = []

    def generate(self, question, context, system_prompt):
        role = next(
            name for text, name in ROLES.items()
            if f"{text} agent" in system_prompt or f"{text} part" in system_prompt
        )
        self.calls.append(role)
        self.contexts.append(context)
        answer = next(self.answers[role])
        return answer if isinstance(answer, str) else json.dumps(answer)

    def reset_usage(self):
        self.calls = []

    def usage(self):
        return {"llm_calls": len(self.calls), "input_tokens": 1, "output_tokens": 1}


def local_candidate(name, score=0.9, semantic=0.8, rerank=0.0, text=None):
    return {
        "context_id": name, "context": text or f"text of {name}", "source": name,
        "metadata": {}, "score": score, "semantic_score": semantic,
        "cross_encoder_score": rerank,
    }


def web_result(score, text="web text"):
    return {"context": text, "context_id": "url", "score": score, "source": "web"}


class FakeSearches:
    """fallback_v3 real con búsquedas local y web falsas, que anota."""

    def __init__(self, local, web=None):
        self.local_queries, self.web_queries = [], []

        def search(question, top_k):
            self.local_queries.append(question)
            found = local[question] if isinstance(local, dict) else local
            return [dict(item) for item in found]

        def retrieve(question):
            self.web_queries.append(question)
            return dict(web or {"context": "", "score": 0.0})

        self.retriever = FallbackRetriever(
            None, None,
            local_retriever=SimpleNamespace(search=search, embedder=None),
            web_retriever=SimpleNamespace(retrieve=retrieve),
        )


# Mejor local aceptado sin web: supera el umbral y el margen.
CLEAR = [local_candidate(name, rerank=rank) for name, rank in (("a", 3), ("b", 2), ("c", 1))]
# Sin margen entre los dos primeros: se consulta la web.
CLOSE = [local_candidate(name, semantic=0.5) for name in ("a", "b", "c")]


def shown_ids(result):
    return [result["context_id"], *(x["context_id"] for x in result["alternatives"])]


# --- A: varios pasajes por consulta -----------------------------------------

@pytest.mark.parametrize(("local", "web", "expected", "web_calls"), [
    (CLEAR, None, ["a", "b", "c"], 0),
    (CLOSE, web_result(0.4), ["a", "b", "c"], 1),
    (CLOSE, web_result(0.9), ["url", "a", "b"], 1),
    ([], web_result(0.9), ["url"], 1),
])
def test_first_passage_is_the_current_one_and_local_ones_follow(
    local, web, expected, web_calls
):
    today = FakeSearches(local, web).retriever.retrieve(QUESTION)
    searches = FakeSearches(local, web)

    result = searches.retriever.retrieve(QUESTION, n_passages=3)

    assert shown_ids(result) == expected
    assert "alternatives" not in today
    assert {key: result[key] for key in today} == today
    assert (len(searches.local_queries), len(searches.web_queries)) == (1, web_calls)


def test_n_passages_is_the_maximum():
    result = FakeSearches(CLEAR).retriever.retrieve(QUESTION, n_passages=2)
    assert shown_ids(result) == ["a", "b"]


def test_repeated_texts_and_low_scores_are_left_out():
    local = [
        local_candidate("a", rerank=3),
        local_candidate("copy", rerank=2, text=" text of a "),
        # La puntuación total pasa el mínimo, pero la que se compara no.
        local_candidate("low", rerank=1, score=0.49, semantic=0.34),
    ]
    result = FakeSearches(local).retriever.retrieve(QUESTION, n_passages=3)
    assert shown_ids(result) == ["a"]


@pytest.mark.parametrize(("question", "local"), [
    ("hello", CLEAR),
    (QUESTION, [local_candidate("a", score=0.3, semantic=0.3), local_candidate("b", 0.3, 0.3)]),
])
def test_retriever_abstention_does_not_change_with_three_passages(question, local):
    retriever = FakeSearches(local).retriever
    expected = retriever.retrieve(question)
    assert expected["context"] == ""
    assert retriever.retrieve(question, n_passages=3) == expected

    llm = FakeLLM(planner=[PLAN], step_definer=[{"steps": [question]}])
    result = MultiAgentPipeline(llm, retriever, extractor_passages=3).run(question)

    # Ni el Extractor, ni el Synthesizer ni el Validator llaman al modelo.
    assert llm.calls == ["planner", "step_definer"]
    assert (result["answer"], result["evidence"]) == ("", [])


def test_ids_are_unique_when_only_the_last_candidate_is_accepted():
    local = {
        "query 1": CLEAR,
        "query 2": [local_candidate(n, rerank=-i) for i, n in enumerate("def")],
        "query 3": [local_candidate(n, rerank=-i) for i, n in enumerate("ghi")],
    }
    llm = FakeLLM(extractor=[
        assess("C3", coverage="insufficient", next_query="query 2"),
        assess("C3", "C5"),
        assess("C6"),
    ])
    wrapper = SingleContextRetriever(FakeSearches(local).retriever)

    result = ExtractorAgent(llm, wrapper, n_passages=3).run(
        {"question": "q", "subtasks": ["query 1", "query 3"]}
    )

    assert [(item["id"], item["context_id"]) for item in result["evidence"]] == [
        ("C3", "c"), ("C5", "e"), ("C6", "g"),
    ]
    for context in llm.contexts:
        ids = [item["id"] for item in json.loads(context)["candidate_passages"]]
        assert len(ids) == len(set(ids))

    # La traza dice qué se vio y qué se aceptó; retrievals guarda los textos.
    second = result["trace"][-1]["queries"][1]
    assert [(item["id"], item["context_id"]) for item in second["candidates"]] == [
        ("C3", "c"), ("C4", "d"), ("C5", "e"), ("C6", "f"),
    ]
    assert second["decision"]["relevant_ids"] == ["C3", "C5"]
    logged = wrapper.usage()["retrievals"][1]
    assert [logged["context"], *(x["context"] for x in logged["alternatives"])] == [
        "text of d", "text of e", "text of f",
    ]


# --- B: borrador repetido tras el rechazo -----------------------------------

def run_retry(drafts, validations, **options):
    """Ejecuta una pregunta en la que el Validator rechaza el primer borrador."""
    llm = FakeLLM(
        planner=[PLAN], step_definer=[{"steps": [QUESTION]}],
        extractor=[assess("C1"), assess("C1")],
        synthesizer=drafts, validator=validations,
    )
    retriever = FakeSearches(CLEAR).retriever
    result = MultiAgentPipeline(llm, retriever, **options).run(QUESTION)
    return result, llm.calls


def test_repeated_draft_is_accepted_without_calling_the_validator_again():
    result, calls = run_retry(
        ["In Paris, France.", "in  paris, france"], [REJECTED], accept_repeated_draft=True
    )

    assert result["answer"] == "in  paris, france"
    assert calls.count("validator") == 1
    assert result["trace"][-1]["agent"] == "validator"
    assert result["trace"][-1]["validation"]["accepted_by_repetition"] is True


@pytest.mark.parametrize(("drafts", "options"), [
    (["Paris", "Paris"], {}),
    (["Paris", "London"], {"accept_repeated_draft": True}),
    # Los símbolos distinguen respuestas.
    (["C++", "C#"], {"accept_repeated_draft": True}),
    (["-5", "5"], {"accept_repeated_draft": True}),
    (["$5", "€5"], {"accept_repeated_draft": True}),
    (["1,500", "1.500"], {"accept_repeated_draft": True}),
    # Solo se quita un punto final.
    (["Paris", "Paris.."], {"accept_repeated_draft": True}),
    # Un punto solo queda vacío: no hay nada que comparar.
    ([".", "."], {"accept_repeated_draft": True}),
])
def test_validator_still_decides_in_the_other_cases(drafts, options):
    result, calls = run_retry(drafts, [REJECTED, REJECTED], **options)

    assert result["answer"] == ""
    assert calls.count("validator") == 2
    assert "accepted_by_repetition" not in result["validation"]


def test_empty_draft_is_never_accepted():
    result, calls = run_retry(
        ["Paris", "<ABSTAIN>"], [REJECTED], accept_repeated_draft=True
    )
    assert result["answer"] == ""
    assert result["validation"]["supported"] is False


def test_two_empty_drafts_are_not_a_repetition():
    pipeline = MultiAgentPipeline(FakeLLM(), None, accept_repeated_draft=True)
    result = pipeline.validator.run(
        {"question": QUESTION, "draft_answer": "", "rejected_draft": "",
         "evidence": [{"id": "C1"}]}
    )
    assert result["validation"]["supported"] is False


def test_repeated_draft_without_evidence_is_not_accepted():
    pipeline = MultiAgentPipeline(FakeLLM(), None, accept_repeated_draft=True)
    result = pipeline.validator.run(
        {"question": QUESTION, "draft_answer": "Paris", "rejected_draft": "Paris",
         "evidence": []}
    )
    assert result["validation"]["supported"] is False


def test_without_retry_nothing_changes():
    no_queries = {**REJECTED, "follow_up_queries": []}
    default = run_retry(["Paris"], [no_queries])
    assert run_retry(["Paris"], [no_queries], accept_repeated_draft=True) == default


@pytest.mark.parametrize("enabled", [True, False])
def test_metrics_count_repeated_drafts_only_with_the_option(tmp_path, enabled):
    def answer(question):
        fields = {"accepted_repeated_draft": question == "q1"} if enabled else {}
        return {"prediction": "x", **fields}

    samples = [
        {"question_id": q, "question": q, "answer": "x", "has_answer": True}
        for q in ("q0", "q1")
    ]
    metrics = run_evaluation(samples, answer, FakeLLM(), None, tmp_path / "out", {})

    expected = {"count": 1, "total": 2, "percent": 50.0, "question_ids": ["q1"]}
    assert metrics.get("accepted_repeated_drafts") == (expected if enabled else None)


# --- C: sin Step Definer con un solo paso -----------------------------------

def run_steps(plan, **options):
    llm = FakeLLM(
        planner=[plan], step_definer=[{"steps": ["a", "b"]}],
        extractor=[assess("C1"), assess("C1")], synthesizer=["Paris"],
        validator=[APPROVED],
    )
    result = MultiAgentPipeline(llm, FakeSearches(CLEAR).retriever, **options).run(QUESTION)
    return result, llm


def test_step_definer_is_skipped_with_one_step_and_the_rest_is_the_same():
    default, default_llm = run_steps(PLAN)
    result, llm = run_steps(PLAN, skip_step_definer=True)

    assert default_llm.calls == [
        "planner", "step_definer", "extractor", "synthesizer", "validator",
    ]
    assert llm.calls == ["planner", "extractor", "synthesizer", "validator"]
    # Los demás agentes reciben exactamente lo mismo.
    assert llm.contexts == [default_llm.contexts[0], *default_llm.contexts[2:]]
    assert result["trace"][1] == {**default["trace"][1], "skipped": True}
    assert (result["answer"], result["evidence"]) == (
        default["answer"], default["evidence"]
    )


def test_step_definer_is_used_with_several_steps():
    default, default_llm = run_steps(TWO_STEPS)
    result, llm = run_steps(TWO_STEPS, skip_step_definer=True)

    assert (result, llm.calls) == (default, default_llm.calls)
    assert result["trace"][1]["subtasks"] == ["a", "b"]


# --- Menos agentes: sin Planner ni Step Definer, y sin Validator -------------

def test_without_planner_the_plan_is_the_one_used_when_its_json_is_invalid():
    default, default_llm = run_steps("no es JSON")
    result, llm = run_steps(PLAN, skip_planner=True)

    assert llm.calls == ["extractor", "synthesizer", "validator"]
    # El Extractor y los demás reciben lo mismo que con el plan por defecto.
    assert llm.contexts == default_llm.contexts[2:]
    planner, step_definer = result["trace"][:2]
    assert planner == {**default["trace"][0], "skipped": True}
    assert step_definer == {
        "agent": "step_definer", "subtasks": [QUESTION], "skipped": True,
    }
    assert result["answer"] == default["answer"] == "Paris"
    assert result["invalid_json_calls"] == 0


def test_without_planner_the_validator_can_still_ask_for_a_retry():
    result, calls = run_retry(["Rome", "Paris"], [REJECTED, APPROVED], skip_planner=True)

    assert result["answer"] == "Paris"
    assert calls == ["extractor", "synthesizer", "validator"] * 2


def test_without_validator_the_first_draft_is_the_answer():
    result, calls = run_retry(["Paris", "Rome"], [REJECTED], skip_validator=True)

    assert result["answer"] == "Paris"
    assert calls == ["planner", "step_definer", "extractor", "synthesizer"]
    # Nadie ha comprobado el borrador, así que no consta como validado.
    assert result["validation"] == {"skipped": True}
    assert result["trace"][-1] == {"agent": "validator", "validation": {"skipped": True}}


def test_without_validator_the_synthesizer_can_still_abstain():
    result, _ = run_retry(["<ABSTAIN>"], [], skip_validator=True)
    assert result["answer"] == ""


def test_two_agents_only_make_two_calls():
    result, calls = run_retry(["Paris"], [], skip_planner=True, skip_validator=True)

    assert (result["answer"], calls) == ("Paris", ["extractor", "synthesizer"])


# --- Las tres juntas, y ninguna ---------------------------------------------

def test_the_three_options_work_together():
    llm = FakeLLM(
        planner=[PLAN], extractor=[assess("C3"), assess("C3", "C4")],
        synthesizer=["Paris", "paris."], validator=[REJECTED],
    )
    local = {QUESTION: CLEAR, FOLLOW_UP: [local_candidate("d")]}
    result = MultiAgentPipeline(
        llm, FakeSearches(local).retriever, extractor_passages=3,
        accept_repeated_draft=True, skip_step_definer=True,
    ).run(QUESTION)

    assert llm.calls == [
        "planner", "extractor", "synthesizer", "validator", "extractor", "synthesizer",
    ]
    assert result["answer"] == "paris."
    assert [item["id"] for item in result["evidence"]] == ["C3", "C4"]


def test_defaults_do_not_add_anything_to_the_outputs():
    llm = FakeLLM(
        planner=[PLAN], step_definer=[{"steps": [QUESTION]}],
        extractor=[assess("C1"), assess("C1")],
        synthesizer=["Paris", "Paris"], validator=[REJECTED, APPROVED],
    )
    wrapper = SingleContextRetriever(FakeSearches(CLEAR).retriever)
    result = MultiAgentPipeline(llm, wrapper).run(QUESTION)

    assert llm.calls == [
        "planner", "step_definer", "extractor", "synthesizer", "validator",
        "extractor", "synthesizer", "validator",
    ]
    assert result["trace"][1] == {"agent": "step_definer", "subtasks": [QUESTION]}
    assert set(result["trace"][2]["queries"][0]) == {
        "task", "query", "attempt", "decision",
    }
    assert result["validation"] == APPROVED
    assert set(wrapper.usage()["retrievals"][0]) == {
        "query", "context", "context_id", "source", "score", "web_searches",
    }
