"""Compare local retrieval and fallback quality for RAG v1, v2 and v3.

The script evaluates local retrieval against gold context IDs and evaluates
fallback as an abstention/routing policy using has_answer. Web results are
reported separately because semantic similarity alone cannot establish
factual correctness. v3 shares v2's local retriever implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocess.preprocess import prepare_dataset  # noqa: E402
from src.retrieval.fallback_retriever import (  # noqa: E402
    FallbackRetriever as V1FallbackRetriever,
)
from src.retrieval.v2.fallback_retriever import (  # noqa: E402
    FallbackRetriever as V2FallbackRetriever,
)
from src.retrieval.v2.web_retriever import WebRetriever  # noqa: E402
from src.retrieval.v3.fallback_retriever import (  # noqa: E402
    FallbackRetriever as V3FallbackRetriever,
)

DEFAULT_QUESTIONS = ROOT / "data" / "questions_train.json"
DEFAULT_CONTEXTS = ROOT / "data" / "contexts.json"
DEFAULT_INDEX = ROOT / "models" / "context_embeddings.pt"
DEFAULT_OUTPUT = ROOT / "results" / "retrieval_fallback_comparison"
TOP_K_VALUES = (1, 3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara retrieval local y fallback de RAG v1 frente a v2."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--contexts", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--v1-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument(
        "--v2-index",
        type=Path,
        default=None,
        help=(
            "Índice de v2. Por defecto reutiliza --v1-index "
            "si usa el mismo bi-encoder."
        ),
    )
    parser.add_argument(
        "--v3-index",
        type=Path,
        default=None,
        help="Índice de v3. Por defecto reutiliza el índice de v2.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        help="Dispositivo PyTorch: auto, cpu o cuda.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.35,
        help="Umbral mínimo de aceptación de v3 (por defecto: 0.35).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="No consulta Internet: mide solo aceptación local y abstención.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_test_records(
    questions_path: Path,
    contexts_path: Path,
    test_size: float,
    seed: int,
) -> list[dict[str, Any]]:
    dataset = prepare_dataset(questions_path, contexts_path)
    raw_questions = json.loads(questions_path.read_text(encoding="utf-8"))
    indices = np.arange(len(dataset))
    _, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=[item["has_answer"] for item in dataset],
    )

    records = []
    for index in test_indices:
        item = dataset[int(index)]
        records.append(
            {
                **item,
                "dataset_index": int(index),
                "gold_context_id": raw_questions[int(index)].get("context"),
            }
        )
    return records


def ranking_metrics(
    records: list[dict[str, Any]],
    key: str,
    k: int,
) -> dict[str, Any]:
    labeled = [row for row in records if row["gold_context_id"]]
    hits = []
    reciprocal_ranks = []
    for row in labeled:
        ranked_ids = row[key]
        gold_id = row["gold_context_id"]
        hits.append(gold_id in ranked_ids[:k])
        try:
            rank = ranked_ids.index(gold_id) + 1
        except ValueError:
            rank = None
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    return {
        "n_labeled": len(labeled),
        "hit_rate": round(float(np.mean(hits)), 4) if hits else 0.0,
        "recall_at_k": round(float(np.mean(hits)), 4) if hits else 0.0,
        "mrr": round(float(np.mean(reciprocal_ranks)), 4)
        if reciprocal_ranks else 0.0,
    }


def fallback_metrics(
    rows: list[dict[str, Any]], version: str
) -> dict[str, Any]:
    accepted = [
        row for row in rows
        if row[f"{version}_fallback_source"] != "none"
    ]
    answerable = [row for row in rows if row["has_answer"]]
    unanswerable = [row for row in rows if not row["has_answer"]]
    accepted_answerable = [
        row for row in answerable
        if row[f"{version}_fallback_source"] != "none"
    ]
    accepted_unanswerable = [
        row for row in unanswerable
        if row[f"{version}_fallback_source"] != "none"
    ]

    return {
        "version": version,
        "total": len(rows),
        "coverage": round(len(accepted) / len(rows), 4) if rows else 0.0,
        "answerable_accept_rate": (
            round(len(accepted_answerable) / len(answerable), 4)
            if answerable else 0.0
        ),
        "unanswerable_abstention_rate": (
            round(1 - len(accepted_unanswerable) / len(unanswerable), 4)
            if unanswerable else 0.0
        ),
        "accepted_precision_proxy": (
            round(
                sum(row["has_answer"] for row in accepted) / len(accepted),
                4,
            )
            if accepted else 0.0
        ),
        "local_rate": round(
            sum(row[f"{version}_fallback_source"] == "local" for row in rows)
            / len(rows), 4
        ) if rows else 0.0,
        "web_rate": round(
            sum(row[f"{version}_fallback_source"] == "web" for row in rows)
            / len(rows), 4
        ) if rows else 0.0,
        "abstention_rate": round(
            sum(row[f"{version}_fallback_source"] == "none" for row in rows)
            / len(rows), 4
        ) if rows else 0.0,
    }


def make_fallback(
    retriever_class: Any,
    index_path: Path,
    device: torch.device,
    threshold: float | None,
    margin: float | None,
    offline: bool,
) -> Any:
    kwargs: dict[str, Any] = {"index_path": str(index_path), "device": device}
    if threshold is not None:
        kwargs["threshold"] = threshold
    if margin is not None:
        kwargs["margin"] = margin
    fallback = retriever_class(**kwargs)

    if offline:
        def empty_web_result(_question: str) -> dict[str, Any]:
            return {
                "context": "",
                "context_id": "none",
                "score": 0.0,
                "source": "none",
                "chunks": [],
                "sources": [],
            }

        fallback.web_retriever.retrieve = empty_web_result
    return fallback


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")

    v2_index = args.v2_index or args.v1_index
    v3_index = args.v3_index or v2_index
    for index_path in (args.v1_index, v2_index, v3_index):
        if not index_path.is_file():
            raise FileNotFoundError(f"No existe el índice: {index_path}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta CUDA.")

    records = load_test_records(
        args.questions, args.contexts, args.test_size, args.seed
    )
    print(f"Test: {len(records)} preguntas | dispositivo: {device}")
    print("Cargando retrievers v1, v2 y v3...")

    # Reuse the local retrievers owned by each fallback. This avoids
    # loading duplicate embedding and cross-encoder models into VRAM.
    v1_fallback = make_fallback(
        V1FallbackRetriever, args.v1_index, device,
        args.threshold, args.margin, args.offline,
    )
    v2_fallback = make_fallback(
        V2FallbackRetriever, v2_index, device,
        args.threshold, args.margin, args.offline,
    )
    v1_retriever = v1_fallback.local_retriever
    v2_retriever = v2_fallback.local_retriever

    # v3 utiliza el mismo ContextRetriever que v2. Compartimos la instancia
    # local para evitar cargar otra copia del Bi-Encoder y Cross-Encoder.
    v3_web_retriever = WebRetriever(embedder=v2_retriever.embedder)
    v3_fallback = V3FallbackRetriever(
        index_path=str(v3_index),
        device=device,
        threshold=args.threshold,
        margin=args.margin,
        min_score=args.min_score,
        local_retriever=v2_retriever,
        web_retriever=v3_web_retriever,
    )
    if args.offline:
        def empty_v3_web_result(_question: str) -> dict[str, Any]:
            return {
                "context": "",
                "context_id": "none",
                "score": 0.0,
                "source": "none",
                "chunks": [],
                "sources": [],
            }
        v3_fallback.web_retriever.retrieve = empty_v3_web_result
    v3_retriever = v3_fallback.local_retriever

    detailed_rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for position, row in enumerate(records, start=1):
        question = row["question"]
        output: dict[str, Any] = {
            "dataset_index": row["dataset_index"],
            "question": question,
            "has_answer": row["has_answer"],
            "gold_context_id": row["gold_context_id"],
        }

        for version, retriever in (
            ("v1", v1_retriever),
            ("v2", v2_retriever),
            # v3 conserva el mismo retrieval local que v2; lo registramos
            # también para que las salidas tengan las tres versiones.
            ("v3", v3_retriever),
        ):
            tick = time.perf_counter()
            results = retriever.search(question, top_k=max(TOP_K_VALUES))
            output[f"{version}_retrieval_seconds"] = round(
                time.perf_counter() - tick, 6
            )
            output[f"{version}_retrieved_ids"] = [
                result["context_id"] for result in results
            ]
            output[f"{version}_retrieved_scores"] = [
                safe_float(result.get("score")) for result in results
            ]
            output[f"{version}_retrieved_cross_encoder_scores"] = [
                safe_float(result.get("cross_encoder_score"))
                for result in results
            ]

        for version, fallback in (
            ("v1", v1_fallback),
            ("v2", v2_fallback),
            ("v3", v3_fallback),
        ):
            tick = time.perf_counter()
            result = fallback.retrieve(question)
            output[f"{version}_fallback_seconds"] = round(
                time.perf_counter() - tick, 6
            )
            output[f"{version}_fallback_source"] = result.get(
                "source", "none"
            )
            output[f"{version}_fallback_route"] = result.get(
                "retrieval", "unknown"
            )
            output[f"{version}_fallback_context_id"] = result.get(
                "context_id", "none"
            )
            output[f"{version}_fallback_score"] = safe_float(
                result.get("score")
            )
            output[f"{version}_fallback_context"] = result.get("context", "")

        detailed_rows.append(output)
        if position % 10 == 0 or position == len(records):
            print(f"Evaluadas {position}/{len(records)} preguntas")

    retrieval_summary = []
    for version in ("v1", "v2", "v3"):
        for k in TOP_K_VALUES:
            metrics = ranking_metrics(
                detailed_rows, f"{version}_retrieved_ids", k
            )
            retrieval_summary.append(
                {"version": version, "k": k, **metrics}
            )

    fallback_summary = [
        fallback_metrics(detailed_rows, version)
        for version in ("v1", "v2")
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions.json").write_text(
        json.dumps(detailed_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output / "retrieval_metrics.json").write_text(
        json.dumps(retrieval_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output / "fallback_metrics.json").write_text(
        json.dumps(fallback_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (args.output / "retrieval_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "version", "k", "n_labeled", "hit_rate",
                "recall_at_k", "mrr",
            ],
        )
        writer.writeheader()
        writer.writerows(retrieval_summary)

    with (args.output / "fallback_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(fallback_summary[0]))
        writer.writeheader()
        writer.writerows(fallback_summary)

    config = {
        "questions": str(args.questions),
        "contexts": str(args.contexts),
        "v1_index": str(args.v1_index),
        "v2_index": str(v2_index),
        "v3_index": str(v3_index),
        "test_size": args.test_size,
        "seed": args.seed,
        "test_examples": len(records),
        "labeled_context_questions": sum(
            bool(row["gold_context_id"]) for row in records
        ),
        "device": str(device),
        "threshold_override": args.threshold,
        "margin_override": args.margin,
        "v3_min_score": args.min_score,
        "offline": args.offline,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "note": (
            "Fallback accepted_precision_proxy mide aceptación en preguntas "
            "marcadas como respondibles; no verifica la factualidad "
            "del contexto. Los resultados web no tienen gold context IDs. "
            "v3 comparte el retrieval local de v2; sus métricas de ranking "
            "local deben ser idénticas. La comparación de scores local/web "
            "de v3 es una política experimental, no una calibración "
            "probabilística."
        ),
    }
    (args.output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== RETRIEVAL ===")
    print(json.dumps(retrieval_summary, ensure_ascii=False, indent=2))
    print("\n=== FALLBACK ===")
    print(json.dumps(fallback_summary, ensure_ascii=False, indent=2))
    print(f"\nResultados guardados en: {args.output}")


if __name__ == "__main__":
    main()
