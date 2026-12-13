"""Single-agent RAG baseline for factual question answering.

The agent owns the complete workflow: retrieve one context, then generate
one answer with a single LLM. Model loading is injected so the architecture
can be compared independently of the selected Hugging Face model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class AnswerGenerator(Protocol):
    """Minimal interface required from a text-generation backend."""

    def generate(self, question: str, context: str, system_prompt: str) -> str:
        """Generate an answer grounded in the supplied context."""


class Retriever(Protocol):
    """Minimal interface required from a context retriever."""

    def retrieve(self, question: str) -> dict[str, Any]:
        """Return the best context and retrieval metadata."""


@dataclass(frozen=True)
class SingleAgentResult:
    question: str
    answer: str
    context: str
    context_id: str | None
    retrieval_score: float | None
    retrieval_source: str | None


class SingleAgent:
    """One LLM agent that retrieves evidence and answers the question.

    There is no delegation, inter-agent communication, critic, or planning
    loop. Retrieval is a conventional tool; only answer generation uses an LLM.
    """

    def __init__(
        self,
        llm: AnswerGenerator,
        retriever: Retriever | None,
        system_prompt: str,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.system_prompt = system_prompt.strip()

    def run(self, question: str) -> SingleAgentResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        question = question.strip()

        retrieved: dict[str, Any] = {}
        if self.retriever is not None:
            retrieved = self.retriever.retrieve(question)

        context = str(retrieved.get("context") or "")
        answer = self.llm.generate(question, context, self.system_prompt).strip()
        return SingleAgentResult(
            question=question,
            answer=answer,
            context=context,
            context_id=retrieved.get("context_id"),
            retrieval_score=retrieved.get("score"),
            retrieval_source=retrieved.get("source"),
        )
