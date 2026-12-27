"""Bucle de evaluación y archivos de salida comunes a los scripts de agentes.

Al compartirlo, el agente único y el multiagente se guardan, se paran y se
miden exactamente igual.
"""
from __future__ import annotations

import json
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from scripts.experiments.infer_and_evaluate import evaluate_by_answer_status
from src.retrieval.web_search_recorder import WebSearchOutage

OUTPUT_NAMES = (
    "experiment_config.json", "predictions.jsonl", "predictions.json", "metrics.json",
)
PACKAGES = ("transformers", "torch", "bitsandbytes", "langgraph", "ddgs")


def check_output_dir(output_dir: Path) -> None:
    """Impide sobrescribir los resultados de otra ejecución."""
    existing = [name for name in OUTPUT_NAMES if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            f"{output_dir} ya tiene resultados ({', '.join(existing)}). "
            "Indica otro --output-dir."
        )


def describe_packages() -> dict[str, str | None]:
    """Devuelve las versiones instaladas de las librerías que más influyen."""
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _rate(count: int, total: int) -> dict[str, Any]:
    percent = round(100 * count / total, 2) if total else None
    return {"count": count, "total": total, "percent": percent}


def summarize_abstention(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mide cuándo responde el sistema; una predicción vacía es abstenerse."""
    answerable = [row for row in rows if row["has_answer"]]
    unanswerable = [row for row in rows if not row["has_answer"]]

    def answered(group: list[dict[str, Any]]) -> int:
        return sum(bool(row["prediction"].strip()) for row in group)

    return {
        "coverage": _rate(answered(rows), len(rows)),
        "correct_abstentions": _rate(
            len(unanswerable) - answered(unanswerable), len(unanswerable)
        ),
        "undue_abstentions": _rate(
            len(answerable) - answered(answerable), len(answerable)
        ),
        "false_accepts": _rate(answered(unanswerable), len(unanswerable)),
    }


def summarize_cost(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula totales y medias de tokens y llamadas, y la latencia."""
    if not rows:
        return {}
    summary: dict[str, Any] = {}
    for field in ("llm_calls", "input_tokens", "output_tokens"):
        total = sum(row[field] for row in rows)
        summary[f"total_{field}"] = total
        summary[f"mean_{field}"] = round(total / len(rows), 2)
    for field in (
        "truncated_calls", "token_limit_calls", "invalid_json_calls",
        "web_searches", "web_cache_hits", "web_failed_searches",
        "network_seconds", "cache_saved_seconds",
    ):
        # No todos los sistemas usan JSON ni buscan en la web.
        summary[f"total_{field}"] = round(sum(row.get(field, 0) for row in rows), 4)
    latencies = [row["latency_seconds"] for row in rows]
    summary["mean_latency_seconds"] = round(float(np.mean(latencies)), 4)
    summary["p95_latency_seconds"] = round(float(np.percentile(latencies, 95)), 4)
    if torch.cuda.is_available():
        # Máximo de PyTorch en todo el proceso, incluida la carga del modelo.
        summary["gpu_peak_allocated_gib"] = round(
            torch.cuda.max_memory_allocated() / 1024**3, 2
        )
        summary["gpu_peak_reserved_gib"] = round(
            torch.cuda.max_memory_reserved() / 1024**3, 2
        )
    return summary


def summarize_web_failures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Cuenta las búsquedas en vivo sin resultado o con error."""
    live = sum(
        row.get("web_searches", 0) - row.get("web_cache_hits", 0) for row in rows
    )
    failed = sum(row.get("web_failed_searches", 0) for row in rows)
    return {
        "live_searches_without_results_or_with_error": _rate(failed, live),
        "affected_question_ids": [
            row["question_id"] for row in rows if row.get("web_failed_searches")
        ],
    }


def summarize_repeated_drafts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Cuenta los borradores aceptados por repetirse tras un rechazo."""
    accepted = [row["question_id"] for row in rows if row["accepted_repeated_draft"]]
    return {**_rate(len(accepted), len(rows)), "question_ids": accepted}


def build_metrics(
    rows: list[dict[str, Any]], n_expected: int, stop_reason: str | None
) -> dict[str, Any]:
    """Reúne las métricas. Las preguntas con error no son abstenciones."""
    completed = [row for row in rows if row["error"] is None]
    # El campo solo existe si se ejecuta con --accept-repeated-draft.
    repeated = (
        {"accepted_repeated_drafts": summarize_repeated_drafts(completed)}
        if any("accepted_repeated_draft" in row for row in completed) else {}
    )
    return {
        **evaluate_by_answer_status(completed),
        "abstention": summarize_abstention(completed),
        "cost": summarize_cost(completed),
        "web_failures": summarize_web_failures(rows),
        **repeated,
        "errors": {
            **_rate(len(rows) - len(completed), len(rows)),
            "question_ids": [
                row["question_id"] for row in rows if row["error"] is not None
            ],
            "treatment": (
                "Excluidas de EM/F1, abstención y coste; no cuentan como "
                "abstención. total_evaluated solo incluye las completadas."
            ),
        },
        "run": {
            "valid": stop_reason is None,
            "invalid_reason": stop_reason,
            "expected_questions": n_expected,
            "processed_questions": len(rows),
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def run_evaluation(
    samples: list[dict[str, Any]],
    answer_question: Callable[[str], dict[str, Any]],
    llm: Any,
    retriever: Any,
    output_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Responde las preguntas guardando cada una en cuanto termina.

    Args:
        samples: Preguntas que se evalúan.
        answer_question: Devuelve ``prediction`` y los campos propios del sistema.
        llm: Generador que registra tokens y llamadas.
        retriever: Recuperador que registra evidencias y búsquedas, o ``None``.
        output_dir: Carpeta de salida, sin resultados anteriores.
        config: Configuración, que se escribe antes de empezar.

    Returns:
        Las métricas guardadas en ``metrics.json``.

    Raises:
        SystemExit: Si la pasada se anula por fallo continuado de la web.
    """
    check_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "experiment_config.json"
    # Si el proceso muere a medias, en el archivo queda "running".
    _write_json(config_path, {**config, "run_status": "running"})

    rows: list[dict[str, Any]] = []
    stop_reason = None
    with (output_dir / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for index, sample in enumerate(samples, start=1):
            llm.reset_usage()
            if retriever is not None:
                retriever.reset_usage()
            result: dict[str, Any] = {"prediction": None}
            error = None
            started = time.perf_counter()
            try:
                result = answer_question(sample["question"])
            except WebSearchOutage as outage:
                error = stop_reason = str(outage)
            except Exception as exception:
                error = repr(exception)
            row = {
                "question_id": sample["question_id"],
                "question": sample["question"],
                "reference": sample["answer"],
                "has_answer": sample["has_answer"],
                "error": error,
                "latency_seconds": round(time.perf_counter() - started, 4),
                **result,
                **llm.usage(),
                **(retriever.usage() if retriever is not None else {}),
            }
            rows.append(row)
            file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            file.flush()
            shown = f"ERROR {error}" if error else result["prediction"]
            print(f"[{index}/{len(samples)}] {shown[:120]}")
            if stop_reason:
                break

    metrics = build_metrics(rows, len(samples), stop_reason)
    _write_json(output_dir / "predictions.json", rows)
    _write_json(output_dir / "metrics.json", metrics)
    status = "invalid" if stop_reason else "completed"
    _write_json(config_path, {**config, "run_status": status})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados guardados en: {output_dir}")
    if stop_reason:
        raise SystemExit(f"PASADA ANULADA: {stop_reason}")
    return metrics
