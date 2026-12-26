"""Pruebas del Synthesizer con ejemplos. Modelo falso, sin red ni GPU."""
import hashlib
import json

import pytest

pytest.importorskip("langgraph")

from scripts.agents.run_multi_agent import (  # noqa: E402
    SHORT_SYNTHESIZER_PROMPT,
    build_short_synthesizer_prompt,
)
from scripts.agents.run_single_agent import sample_few_shot_examples  # noqa: E402
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402
from src.agents.multi_agent.pipeline import SYNTHESIZER_PROMPT  # noqa: E402

# Prompt con el que se obtuvieron E-002 y E-004.
ORIGINAL_SHA256 = "0f202947f9ad3fcad0cb65e527b262f73783e5523e10f097e04d7c0ae2bb42d1"


class FakeLLM:
    """Responde según el agente que pregunta y guarda los prompts recibidos."""

    def __init__(self, answer="Paris"):
        self.answer = answer
        self.prompts = []

    def generate(self, question, context, system_prompt):
        self.prompts.append(system_prompt)
        if "Synthesizer" in system_prompt:
            return self.answer
        return json.dumps({
            "coverage": "sufficient", "relevant_ids": ["C1"], "supported": True,
        })


class FakeRetriever:
    def retrieve(self, query):
        return {"context": "Paris is the capital of France.", "context_id": "c1"}


@pytest.fixture
def train_data():
    return [
        {
            "question": f"question {i}?", "answer": f"answer {i}",
            "context": f'context "{i}"', "has_answer": True, "has_context": True,
        }
        for i in range(10)
    ] + [{"question": "hello?", "answer": "", "context": "", "has_answer": False}]


def test_default_prompt_is_the_one_used_in_previous_experiments():
    llm = FakeLLM()
    MultiAgentPipeline(llm, FakeRetriever()).run("Capital of France?")

    used = next(prompt for prompt in llm.prompts if "Synthesizer" in prompt)
    assert hashlib.sha256(used.encode()).hexdigest() == ORIGINAL_SHA256


def test_short_prompt_keeps_the_rules_and_adds_the_single_agent_examples(train_data):
    prompt = build_short_synthesizer_prompt(train_data, seed=42)

    assert prompt.startswith(SYNTHESIZER_PROMPT)
    # La única señal de abstención es <ABSTAIN>, no la cadena vacía de few_shot.md.
    assert '""' not in SHORT_SYNTHESIZER_PROMPT.read_text(encoding="utf-8")
    assert "{example_" not in prompt
    for example in sample_few_shot_examples(train_data, 4, seed=42):
        # El contexto es JSON válido, como la evidencia que recibe el agente.
        evidence = json.dumps({"evidence": [{"id": "C1", "context": example["context"]}]})
        assert (
            f"Context:\n{evidence}\n\nQuestion: {example['question']}\n\n"
            f"Answer: {example['answer']}\n"
        ) in prompt


def test_only_the_synthesizer_prompt_changes():
    default, short = FakeLLM(), FakeLLM()
    MultiAgentPipeline(default, FakeRetriever()).run("Capital of France?")
    MultiAgentPipeline(
        short, FakeRetriever(), synthesizer_prompt="Synthesizer: short"
    ).run("Capital of France?")

    changed = [
        new for old, new in zip(default.prompts, short.prompts, strict=True)
        if old != new
    ]
    assert changed == ["Synthesizer: short"]


def test_abstention_works_with_another_prompt():
    pipeline = MultiAgentPipeline(
        FakeLLM("<ABSTAIN>"), FakeRetriever(), synthesizer_prompt="Synthesizer: short"
    )
    assert pipeline.run("Capital of France?")["answer"] == ""
