from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from src.training.finetuning import (
    create_retriever,
    encode_prompt,
    filter_training_samples,
    select_demonstrations,
)


class CharacterTokenizer:
    chat_template = "character-template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        system = messages[0]["content"]
        user = messages[1]["content"]
        return f"<system>{system}</system><user>{user}</user><assistant>"

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(token) for token in token_ids)


def test_encode_prompt_truncates_context_but_preserves_question_and_system():
    tokenizer = CharacterTokenizer()
    system = "Follow the system instructions."
    question = "Which city is the capital?"
    context = "irrelevant context " * 100
    max_tokens = len(
        tokenizer(
            "<system>Follow the system instructions.</system>"
            "<user>Context:\nNo context is available.\n\n"
            "Question: Which city is the capital?</user><assistant>",
            add_special_tokens=False,
        )["input_ids"]
    ) + 35

    token_ids, used_context, truncated = encode_prompt(
        tokenizer, system, question, context, max_tokens
    )
    rendered = tokenizer.decode(token_ids)

    assert truncated is True
    assert len(token_ids) <= max_tokens
    assert system in rendered
    assert question in rendered
    assert used_context
    assert len(used_context) < len(context)


def test_encode_prompt_fails_instead_of_truncating_question():
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="superan el presupuesto"):
        encode_prompt(
            tokenizer,
            "Long system instructions",
            "A question that must remain complete",
            "Some context",
            max_input_tokens=10,
        )


def test_select_four_demonstrations_can_include_abstention_example():
    samples = [
        {
            "question": f"Question {index}",
            "answer": f"Answer {index}",
            "context": f"Evidence {index}",
            "has_answer": True,
        }
        for index in range(3)
    ]
    samples.append({
        "question": "Unanswerable question",
        "answer": "",
        "context": "",
        "has_answer": False,
    })

    examples = select_demonstrations(samples, 4)

    assert len(examples) == 4
    assert examples[-1]["answer"] == ""


def test_select_zero_demonstrations_returns_empty_list():
    assert select_demonstrations([], 0) == []



def test_filter_training_samples_drops_answerable_without_context():
    samples = [
        {
            "question": "Answerable with evidence",
            "answer": "Paris",
            "context": "Paris is the capital of France.",
            "has_answer": True,
        },
        {
            "question": "Answerable without evidence",
            "answer": "London",
            "context": "",
            "has_answer": True,
        },
        {
            "question": "Unanswerable",
            "answer": "",
            "context": "",
            "has_answer": False,
        },
    ]

    kept, excluded = filter_training_samples(samples, "gold")

    assert len(kept) == 2
    assert len(excluded) == 1
    assert excluded[0]["question"] == "Answerable without evidence"


def test_filter_training_samples_keeps_everything_for_no_context_baseline():
    samples = [
        {"question": "Q", "answer": "A", "context": "", "has_answer": True}
    ]

    kept, excluded = filter_training_samples(samples, "none")

    assert kept == samples
    assert excluded == []



def test_create_retriever_v3_uses_configured_thresholds(monkeypatch):
    captured = {}

    class FakeFallbackRetriever:
        def __init__(self, index_path, **kwargs):
            captured["index_path"] = index_path
            captured.update(kwargs)

    fake_module = types.ModuleType(
        "src.retrieval.v3.fallback_retriever"
    )
    fake_module.FallbackRetriever = FakeFallbackRetriever
    monkeypatch.setitem(
        sys.modules, "src.retrieval.v3.fallback_retriever", fake_module
    )
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    retriever = create_retriever(
        "fallback_v3", Path("fake-index.pt"), torch.device("cpu")
    )

    assert isinstance(retriever, FakeFallbackRetriever)
    assert captured["threshold"] == 0.60
    assert captured["margin"] == 0.03
    assert captured["min_score"] == 0.35
    assert captured["use_cross_encoder"] is True
