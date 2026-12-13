"""Single-agent RAG baseline for factual question answering.

The agent owns the complete workflow: retrieve one context, then generate
one answer with a single LLM. Model loading is injected so the architecture
can be compared independently of the selected Hugging Face model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol


ABSTENTION_MARKER = "<ABSTAIN>"

# Models often ignore instructions to emit an empty string and explain their
# refusal instead. Normalize common refusal formulations to a true abstention.
_ABSTENTION_PATTERNS = (
    r"\b(i'?m sorry|sorry),?\s+but\s+i\s+(cannot|can not|can't)\s+"
    r"(provide|give|answer)",
    r"\b(the question|this question)\b.{0,100}\b(cannot|can not|can't)\s+"
    r"be answered\b",
    r"\b(cannot|can not|can't)\s+be answered\b.{0,100}\b(context|provided)",
    r"\bthere is not enough information\b",
    r"\bnot enough information\b.{0,100}\b(answer|respond)",
    r"\bthe context (does not|doesn't) (contain|provide)\b",
    r"\bno (relevant )?(information|context) (is )?(available|provided)\b",
)


def normalize_answer(answer: str) -> str:
    """Convert explicit abstention markers and common refusal text to empty."""
    cleaned = answer.strip()
    if not cleaned:
        return ""
    if cleaned.casefold() in {
        ABSTENTION_MARKER.casefold(),
        "empty answer",
        "no answer",
        "no response",
        "unknown",
        "n/a",
        "nothing",
        '""',
        "''",
    }:
        return ""
    if any(re.search(pattern, cleaned, flags=re.IGNORECASE | re.DOTALL)
           for pattern in _ABSTENTION_PATTERNS):
        return ""
    return cleaned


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
        # In retrieval mode, no evidence means no answer. Avoid asking the
        # model to hallucinate or produce a natural-language refusal.
        if self.retriever is not None and not context.strip():
            answer = ""
        else:
            raw_answer = self.llm.generate(
                question, context, self.system_prompt
            )
            answer = normalize_answer(raw_answer)

        return SingleAgentResult(
            question=question,
            answer=answer,
            context=context,
            context_id=retrieved.get("context_id"),
            retrieval_score=retrieved.get("score"),
            retrieval_source=retrieved.get("source"),
        )
