"""Pruebas del recuento de coste y de la selección de preguntas de prueba."""
import json

import pytest
import torch

from scripts.agents.run_outputs import summarize_cost
from scripts.agents.run_single_agent import (
    HuggingFaceGenerator,
    check_no_prompt_overlap,
    sample_few_shot_examples,
    select_evaluation_data,
    select_pilot_examples,
)
from src.agents.single_agent import SingleAgent


class FakeTokenizer:
    """Un token por palabra; trunca igual que el tokenizador real."""

    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def __init__(self, answers):
        self.answers = iter(answers)

    def __call__(self, prompt, max_length=None, **kwargs):
        n_tokens = len(prompt.split())
        if max_length is None:
            return {"input_ids": [1] * n_tokens}
        n_tokens = min(n_tokens, max_length)
        return {"input_ids": torch.ones((1, n_tokens), dtype=torch.long)}

    def batch_decode(self, token_ids, **kwargs):
        return [next(self.answers)]


class FakeModel:
    """Genera siempre tres tokens."""

    config = type("Config", (), {"is_encoder_decoder": False})()

    def generate(self, input_ids, **kwargs):
        return torch.cat((input_ids, torch.ones((1, 3), dtype=torch.long)), dim=1)


class FakeRetriever:
    def __init__(self, context="Paris is the capital of France."):
        self.context = context

    def retrieve(self, question):
        return {"context": self.context, "context_id": "c1"}


def make_llm(answers, max_length=2048, max_new_tokens=8):
    return HuggingFaceGenerator(
        FakeModel(), FakeTokenizer(answers), torch.device("cpu"),
        max_length, max_new_tokens,
    )


def test_usage_adds_up_several_calls():
    llm = make_llm(["one", "two"])
    llm.generate("q", "c", "short prompt")
    llm.generate("q", "c", "a much longer system prompt")

    usage = llm.usage()

    details = usage["llm_call_details"]
    assert usage["llm_calls"] == 2
    assert usage["output_tokens"] == 6
    assert usage["input_tokens"] == sum(call["input_tokens"] for call in details)
    assert details[1]["input_tokens"] - details[0]["input_tokens"] == 3
    assert [call["raw_output"] for call in details] == ["one", "two"]


def test_input_tokens_are_counted_after_truncation():
    llm = make_llm(["answer"], max_length=10)
    llm.generate("q", "word " * 500, "prompt")

    assert llm.usage()["input_tokens"] == 10
    assert llm.usage()["truncated_calls"] == 1


def test_prompt_that_fits_exactly_is_not_truncated():
    llm = make_llm(["one", "two"])
    llm.generate("q", "c", "prompt")
    exact = llm.usage()["input_tokens"]
    llm.max_length = exact
    llm.generate("q", "c", "prompt")

    assert llm.usage()["llm_call_details"][1]["input_tokens"] == exact
    assert llm.usage()["truncated_calls"] == 0


def test_output_cut_by_the_token_limit_is_counted():
    cut, ended = make_llm(["a"], max_new_tokens=3), make_llm(["a"], max_new_tokens=3)
    ended.tokenizer.eos_token_id = 1  # El modelo falso termina justo con este token.
    cut.generate("q", "c", "p")
    ended.generate("q", "c", "p")

    assert cut.usage()["token_limit_calls"] == 1
    assert ended.usage()["token_limit_calls"] == 0


def test_reset_separates_questions_without_changing_saved_usage():
    llm = make_llm(["one", "two"])
    llm.generate("first", "c", "p")
    first = llm.usage()
    llm.reset_usage()
    llm.generate("second", "c", "p")

    assert first["llm_calls"] == len(first["llm_call_details"]) == 1
    assert llm.usage()["llm_calls"] == 1
    assert llm.usage()["llm_call_details"][0]["raw_output"] == "two"


def test_single_agent_uses_one_call_and_none_without_context():
    llm = make_llm(["Paris"])
    SingleAgent(llm, FakeRetriever(), "prompt").run("Capital of France?")
    assert llm.usage()["llm_calls"] == 1

    llm.reset_usage()
    SingleAgent(llm, FakeRetriever(context=""), "prompt").run("Hello?")
    usage = llm.usage()
    assert (usage["llm_calls"], usage["input_tokens"], usage["output_tokens"]) == (
        0, 0, 0
    )


def test_multi_agent_counts_every_role():
    pytest.importorskip("langgraph")
    from src.agents.multi_agent import MultiAgentPipeline

    llm = make_llm([
        json.dumps({"information_needs": ["capital"], "needs_multiple_steps": False}),
        json.dumps({"steps": ["Capital of France?"]}),
        json.dumps({"coverage": "sufficient", "relevant_ids": ["C1"]}),
        "Paris",
        json.dumps({"supported": True, "issues": [], "follow_up_queries": []}),
    ])

    result = MultiAgentPipeline(llm, FakeRetriever()).run("Capital of France?")

    assert result["answer"] == "Paris"
    assert llm.usage()["llm_calls"] == 5
    assert llm.usage()["output_tokens"] == 15


def test_summarize_cost_reports_totals_means_and_latency():
    rows = [
        {"llm_calls": 1, "input_tokens": 100, "output_tokens": 5, "latency_seconds": 1.0},
        {"llm_calls": 5, "input_tokens": 300, "output_tokens": 15, "latency_seconds": 3.0},
    ]

    cost = summarize_cost(rows)

    assert cost["total_llm_calls"] == 6
    assert cost["mean_input_tokens"] == 200
    assert cost["total_output_tokens"] == 20
    assert cost["mean_latency_seconds"] == 2.0
    assert cost["p95_latency_seconds"] == pytest.approx(2.9)


def make_train_data():
    return [
        {"question": f"question {i}?", "has_answer": i % 6 != 0} for i in range(20)
    ]


def test_pilot_selection_is_deterministic_and_has_unanswerable():
    first = select_pilot_examples(make_train_data(), 5)

    assert first == select_pilot_examples(make_train_data(), 5)
    assert [item["has_answer"] for item in first] == [True] * 4 + [False]


def test_evaluation_data_is_test_split_by_default():
    train, test = make_train_data(), [{"question": "test?", "has_answer": True}]

    assert select_evaluation_data(train, test, 0) == ("test", test)
    split, selected = select_evaluation_data(train, test, 5)
    assert split == "train"
    assert test[0] not in selected


def test_pilot_excludes_few_shot_examples():
    train = [
        {**item, "has_context": True, "context": "text", "answer": "answer"}
        for item in make_train_data()
    ]
    solved = sample_few_shot_examples(train, 4, seed=42)

    _, selected = select_evaluation_data(train, [], 14, seed=42)

    # 16 respondibles menos los 4 ejemplos: caben justo las 12 que se piden.
    assert len(solved) == 4
    assert sum(item["has_answer"] for item in selected) == 12
    assert not any(item in selected for item in solved)


def test_question_already_solved_in_prompt_is_rejected():
    data = [{"question": "Who wrote Hamlet?", "has_answer": True}]

    check_no_prompt_overlap(data, "Another prompt")
    with pytest.raises(ValueError, match="Who wrote Hamlet"):
        check_no_prompt_overlap(data, "Question:\nWho wrote Hamlet?\nAnswer: ...")


def make_sampling_data():
    """40 preguntas de train: 32 respondibles y 8 no respondibles."""
    return [
        {
            "question_id": f"q{i:03d}", "question": f"question {i}?",
            "answer": "answer", "context": "text",
            "has_answer": i % 5 != 0, "has_context": True,
        }
        for i in range(40)
    ]


def test_skipped_sample_does_not_overlap_and_keeps_the_proportion():
    train = make_sampling_data()
    solved = sample_few_shot_examples(train, 4, seed=42)

    _, first = select_evaluation_data(train, [], 15)
    _, second = select_evaluation_data(train, [], 15, skip_examples=15)

    assert [item["has_answer"] for item in second] == [True] * 12 + [False] * 3
    assert not any(item in first or item in solved for item in second)
    assert select_evaluation_data(train, [], 15, skip_examples=0) == ("train", first)


def test_new_sample_fails_when_there_are_not_enough_questions():
    # Quedan 5 no respondibles tras saltar 3, y una muestra de 30 pide 6.
    with pytest.raises(ValueError, match="6 no respondibles, y quedan 16 y 5"):
        select_evaluation_data(make_sampling_data(), [], 30, skip_examples=15)


def test_skipping_without_pilot_does_not_run_the_test_split():
    with pytest.raises(ValueError, match="--pilot-train-examples"):
        select_evaluation_data(make_sampling_data(), [], 0, skip_examples=15)
