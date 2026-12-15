"""Línea base RAG de agente único para responder preguntas con evidencia.

El agente gestiona el flujo completo: recupera un contexto y genera una
respuesta con un único LLM. La carga del modelo se inyecta para comparar la
arquitectura independientemente del modelo de Hugging Face seleccionado.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol


ABSTENTION_MARKER = "<ABSTAIN>"

# Los modelos suelen ignorar la instrucción de devolver una cadena vacía y
# explicar el rechazo. Se normalizan esas respuestas para representar abstención.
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
    """Convierte marcadores de abstención y rechazos comunes en una cadena vacía."""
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
    """Interfaz mínima requerida para un generador de texto."""

    def generate(self, question: str, context: str, system_prompt: str) -> str:
        """Genera una respuesta fundamentada en el contexto proporcionado."""


class Retriever(Protocol):
    """Interfaz mínima requerida para un recuperador de contextos."""

    def retrieve(self, question: str) -> dict[str, Any]:
        """Devuelve el mejor contexto y los metadatos de recuperación."""


@dataclass(frozen=True)
class SingleAgentResult:
    question: str
    answer: str
    context: str
    context_id: str | None
    retrieval_score: float | None
    retrieval_source: str | None


class SingleAgent:
    """Agente con un único LLM que recupera evidencia y responde la pregunta.

    No incluye delegación, comunicación entre agentes, crítica ni planificación
    iterativa. La recuperación es una herramienta convencional; el LLM solo
    interviene para generar la respuesta.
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
        # Si la recuperación está activa y no hay evidencia, no se responde.
        # Así se evita que el modelo alucine o genere un rechazo en lenguaje natural.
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
