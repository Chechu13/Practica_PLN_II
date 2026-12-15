"""Métricas puras para evaluar ordenaciones de recuperación y decisiones de respaldo.

Las métricas de contexto de referencia usan el único ID de contexto anotado por
pregunta. La coincidencia literal de respuestas es una heurística diagnóstica,
no una etiqueta de relevancia semántica.
"""
from __future__ import annotations

import math
import re
from statistics import mean
from typing import Any


def normalize_for_match(text: Any) -> str:
    """Normaliza el texto para comparar frases exactas de forma conservadora."""
    if text is None:
        return ""
    return " ".join(re.findall(r"\w+", str(text).casefold(), flags=re.UNICODE))


def answer_in_context(answer: Any, context: Any) -> bool | None:
    """Indica si aparece la frase normalizada.

    Devuelve None si no hay una respuesta etiquetada.
    """
    normalized_answer = normalize_for_match(answer)
    normalized_context = normalize_for_match(context)
    if not normalized_answer:
        return None
    if not normalized_context:
        return False
    return f" {normalized_answer} " in f" {normalized_context} "


def ranking_metrics(
    records: list[dict[str, Any]],
    ranked_ids_key: str,
    k: int,
) -> dict[str, Any]:
    """Calcula métricas de ordenación con un contexto relevante anotado por consulta."""
    if k <= 0:
        raise ValueError("k debe ser mayor que cero.")

    labeled = [row for row in records if row.get("gold_context_id")]
    hits: list[bool] = []
    reciprocal_ranks: list[float] = []
    ndcg_scores: list[float] = []
    precisions: list[float] = []

    for row in labeled:
        ranked_ids = [str(value) for value in (row.get(ranked_ids_key) or [])]
        gold_id = str(row["gold_context_id"])
        try:
            rank = ranked_ids.index(gold_id) + 1
        except ValueError:
            rank = None

        hit = rank is not None and rank <= k
        hits.append(hit)
        precisions.append((1.0 / k) if hit else 0.0)
        reciprocal_ranks.append((1.0 / rank) if rank is not None else 0.0)
        ndcg_scores.append(
            (1.0 / math.log2(rank + 1))
            if hit and rank is not None
            else 0.0
        )

    denominator = len(labeled)
    return {
        "n_labeled": denominator,
        "hit_rate": round(mean(hits), 4) if denominator else 0.0,
        "recall_at_k": round(mean(hits), 4) if denominator else 0.0,
        "precision_at_k": round(mean(precisions), 4) if denominator else 0.0,
        "mrr": round(mean(reciprocal_ranks), 4) if denominator else 0.0,
        "ndcg_at_k": round(mean(ndcg_scores), 4) if denominator else 0.0,
    }


def answer_match_at_k(
    records: list[dict[str, Any]],
    matches_key: str,
    k: int,
) -> dict[str, Any]:
    """Diagnostica la presencia literal de la respuesta en los contextos recuperados."""
    if k <= 0:
        raise ValueError("k debe ser mayor que cero.")

    labeled = [row for row in records if row.get("has_answer")]
    hits = [
        any((row.get(matches_key) or [])[:k])
        for row in labeled
    ]
    return {
        "n_answerable": len(labeled),
        "answer_string_hit_rate": round(mean(hits), 4) if hits else 0.0,
    }


def fallback_metrics(
    rows: list[dict[str, Any]],
    version: str,
) -> dict[str, Any]:
    """Resume el enrutamiento de respaldo, la abstención, la evidencia y la latencia."""
    source_key = f"{version}_fallback_source"
    accepted = [row for row in rows if row.get(source_key, "none") != "none"]
    answerable = [row for row in rows if row.get("has_answer")]
    unanswerable = [row for row in rows if not row.get("has_answer")]
    accepted_answerable = [
        row for row in answerable if row.get(source_key, "none") != "none"
    ]
    accepted_unanswerable = [
        row for row in unanswerable if row.get(source_key, "none") != "none"
    ]
    answer_checks = [
        row.get(f"{version}_fallback_answer_in_context")
        for row in accepted_answerable
        if row.get(f"{version}_fallback_answer_in_context") is not None
    ]
    gold_labeled = [row for row in answerable if row.get("gold_context_id")]
    gold_matches = [
        str(row.get(f"{version}_fallback_context_id")) == str(row["gold_context_id"])
        for row in gold_labeled
    ]
    retrieval_times = [
        float(row[f"{version}_retrieval_seconds"])
        for row in rows if row.get(f"{version}_retrieval_seconds") is not None
    ]
    fallback_times = [
        float(row[f"{version}_fallback_seconds"])
        for row in rows if row.get(f"{version}_fallback_seconds") is not None
    ]

    total = len(rows)
    return {
        "version": version,
        "total": total,
        "coverage": round(len(accepted) / total, 4) if total else 0.0,
        "answerable_accept_rate": (
            round(len(accepted_answerable) / len(answerable), 4)
            if answerable else 0.0
        ),
        "unanswerable_abstention_rate": (
            round(1 - len(accepted_unanswerable) / len(unanswerable), 4)
            if unanswerable else 0.0
        ),
        "false_accept_rate": (
            round(len(accepted_unanswerable) / len(unanswerable), 4)
            if unanswerable else 0.0
        ),
        "accepted_precision_proxy": (
            round(sum(bool(row.get("has_answer")) for row in accepted) / len(accepted), 4)
            if accepted else 0.0
        ),
        "gold_context_match_rate": (
            round(mean(gold_matches), 4) if gold_matches else 0.0
        ),
        "gold_context_labeled": len(gold_labeled),
        "answer_string_match_rate": (
            round(mean(answer_checks), 4) if answer_checks else 0.0
        ),
        "answer_string_checks": len(answer_checks),
        "local_rate": (
            round(sum(row.get(source_key) == "local" for row in rows) / total, 4)
            if total else 0.0
        ),
        "web_rate": (
            round(sum(row.get(source_key) == "web" for row in rows) / total, 4)
            if total else 0.0
        ),
        "abstention_rate": (
            round(sum(row.get(source_key) == "none" for row in rows) / total, 4)
            if total else 0.0
        ),
        "mean_local_retrieval_seconds": (
            round(mean(retrieval_times), 6) if retrieval_times else 0.0
        ),
        "mean_fallback_seconds": (
            round(mean(fallback_times), 6) if fallback_times else 0.0
        ),
    }
