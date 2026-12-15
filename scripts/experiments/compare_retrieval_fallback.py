"""Evalúa la ordenación local y la calidad integral del respaldo en RAG v1/v2/v3.

Las métricas de ordenación miden la recuperación del único contexto anotado por
pregunta. La coincidencia literal de respuestas es solo una heurística
diagnóstica. Los fragmentos web no se consideran correctos por el mero hecho
de que los devuelva un proveedor de búsqueda.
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

from src.evaluation.retrieval_metrics import (  # noqa: E402
    answer_in_context,
    answer_match_at_k,
    fallback_metrics,
    ranking_metrics,
)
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
VERSIONS = ("v1", "v2", "v3")
TOP_K_VALUES = (1, 3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa la calidad de recuperación de los fallback v1, v2 y v3."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--contexts", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--v1-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument(
        "--v2-index",
        type=Path,
        default=None,
        help="Índice de v2; por defecto reutiliza --v1-index.",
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
        help="Umbral mínimo de aceptación de v3.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Desactiva búsqueda web; evalúa retrieval local y abstención.",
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


def build_per_question_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    flattened = []
    for row in rows:
        for version in VERSIONS:
            flattened.append(
                {
                    "dataset_index": row["dataset_index"],
                    "version": version,
                    "question": row["question"],
                    "answer": row["answer"],
                    "has_answer": row["has_answer"],
                    "gold_context_id": row["gold_context_id"],
                    "retrieved_ids": json.dumps(
                        row.get(f"{version}_retrieved_ids", []),
                        ensure_ascii=False,
                    ),
                    "retrieved_scores": json.dumps(
                        row.get(f"{version}_retrieved_scores", []),
                        ensure_ascii=False,
                    ),
                    "retrieved_cross_encoder_scores": json.dumps(
                        row.get(f"{version}_retrieved_cross_encoder_scores", []),
                        ensure_ascii=False,
                    ),
                    "answer_string_matches_top_k": json.dumps(
                        row.get(f"{version}_retrieved_answer_matches", []),
                    ),
                    "retrieval_seconds": row.get(
                        f"{version}_retrieval_seconds"
                    ),
                    "fallback_source": row.get(
                        f"{version}_fallback_source"
                    ),
                    "fallback_route": row.get(
                        f"{version}_fallback_route"
                    ),
                    "fallback_context_id": row.get(
                        f"{version}_fallback_context_id"
                    ),
                    "fallback_score": row.get(
                        f"{version}_fallback_score"
                    ),
                    "fallback_context": row.get(
                        f"{version}_fallback_context"
                    ),
                    "fallback_answer_in_context": row.get(
                        f"{version}_fallback_answer_in_context"
                    ),
                    "fallback_matches_gold_context": row.get(
                        f"{version}_fallback_matches_gold_context"
                    ),
                    "fallback_seconds": row.get(
                        f"{version}_fallback_seconds"
                    ),
                }
            )
    return flattened


def write_report(
    output_dir: Path,
    retrieval_summary: list[dict[str, Any]],
    fallback_summary: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    lines = [
        "# Retrieval quality evaluation",
        "",
        f"- Test examples: {config['test_examples']}",
        f"- Questions with annotated gold context: {config['labeled_context_questions']}",
        f"- Device: {config['device']}",
        f"- Web enabled: {not config['offline']}",
        f"- Seed / test size: {config['seed']} / {config['test_size']}",
        "",
        "## Local ranking against the annotated context",
        "",
        "| Version | K | N | Hit rate | Precision@K | Recall@K | MRR | nDCG@K | Answer-string hit rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in retrieval_summary:
        lines.append(
            "| {version} | {k} | {n_labeled} | {hit_rate:.3f} | "
            "{precision_at_k:.3f} | {recall_at_k:.3f} | {mrr:.3f} | "
            "{ndcg_at_k:.3f} | {answer_string_hit_rate:.3f} |".format(**item)
        )

    lines.extend(
        [
            "",
            "## End-to-end fallback",
            "",
            "| Version | Coverage | Answerable accept | Unanswerable abstention | False accept | Gold-context match | Answer-string match | Local rate | Web rate | Mean fallback (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in fallback_summary:
        lines.append(
            "| {version} | {coverage:.3f} | {answerable_accept_rate:.3f} | "
            "{unanswerable_abstention_rate:.3f} | {false_accept_rate:.3f} | "
            "{gold_context_match_rate:.3f} | {answer_string_match_rate:.3f} | "
            "{local_rate:.3f} | {web_rate:.3f} | "
            "{mean_fallback_seconds:.4f} |".format(**item)
        )

    lines.extend(
        [
            "",
            "## Interpretation notes",
            "",
            "- Gold-context ranking uses one annotated relevant context per question. "
            "Hit rate and recall@K are therefore identical; precision@K is 1/K "
            "when that single gold context appears in the first K results.",
            "- Answer-string hit rate checks whether the normalized reference answer "
            "appears literally in a retrieved context. It is a conservative diagnostic, "
            "not a semantic relevance or factuality judgement; aliases and paraphrases "
            "may be missed.",
            "- Gold-context match rate checks exact context-ID equality for the final "
            "fallback result. A different context may still contain valid evidence.",
            "- Accepted precision proxy is based on the dataset's answerable label, "
            "not on whether the selected context actually supports the answer.",
            "- Web results do not have annotated gold context IDs in this dataset. "
            "Their quality must be reviewed separately; a successful web lookup is "
            "not proof of factual correctness.",
            "- v3 shares v2's local ContextRetriever implementation, so their local "
            "ranking metrics should match. Differences in end-to-end metrics come "
            "from fallback routing/acceptance policy.",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")

    v2_index = args.v2_index or args.v1_index
    for index_path in (args.v1_index, v2_index):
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

    # v3 usa exactamente el ContextRetriever de v2; compartimos la instancia.
    v3_web_retriever = WebRetriever(embedder=v2_retriever.embedder)
    v3_fallback = V3FallbackRetriever(
        index_path=str(v2_index),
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

    retrievers = {
        "v1": v1_retriever,
        "v2": v2_retriever,
        "v3": v3_fallback.local_retriever,
    }
    fallbacks = {
        "v1": v1_fallback,
        "v2": v2_fallback,
        "v3": v3_fallback,
    }

    detailed_rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    for position, row in enumerate(records, start=1):
        question = row["question"]
        answer = row["answer"]
        output: dict[str, Any] = {
            "dataset_index": row["dataset_index"],
            "question": question,
            "answer": answer,
            "has_answer": row["has_answer"],
            "gold_context_id": row["gold_context_id"],
        }

        for version, retriever in retrievers.items():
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
            output[f"{version}_retrieved_answer_matches"] = [
                answer_in_context(answer, result.get("context", ""))
                for result in results
            ]

        for version, fallback in fallbacks.items():
            tick = time.perf_counter()
            result = fallback.retrieve(question)
            output[f"{version}_fallback_seconds"] = round(
                time.perf_counter() - tick, 6
            )
            output[f"{version}_fallback_source"] = result.get("source", "none")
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
            output[f"{version}_fallback_answer_in_context"] = (
                answer_in_context(answer, result.get("context", ""))
                if row["has_answer"] else None
            )
            output[f"{version}_fallback_matches_gold_context"] = (
                str(result.get("context_id")) == str(row["gold_context_id"])
                if row["gold_context_id"] else None
            )

        detailed_rows.append(output)
        if position % 10 == 0 or position == len(records):
            print(f"Evaluadas {position}/{len(records)} preguntas")

    retrieval_summary = []
    for version in VERSIONS:
        for k in TOP_K_VALUES:
            metrics = ranking_metrics(
                detailed_rows, f"{version}_retrieved_ids", k
            )
            answer_metrics = answer_match_at_k(
                detailed_rows, f"{version}_retrieved_answer_matches", k
            )
            retrieval_summary.append(
                {
                    "version": version,
                    "k": k,
                    **metrics,
                    **answer_metrics,
                }
            )

    fallback_summary = [
        fallback_metrics(detailed_rows, version)
        for version in VERSIONS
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
        fields = [
            "version", "k", "n_labeled", "hit_rate", "recall_at_k",
            "precision_at_k", "mrr", "ndcg_at_k", "n_answerable",
            "answer_string_hit_rate",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retrieval_summary)

    with (args.output / "fallback_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(fallback_summary[0]))
        writer.writeheader()
        writer.writerows(fallback_summary)

    per_question = build_per_question_rows(detailed_rows)
    with (args.output / "per_question.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(per_question[0]))
        writer.writeheader()
        writer.writerows(per_question)

    config = {
        "questions": str(args.questions),
        "contexts": str(args.contexts),
        "v1_index": str(args.v1_index),
        "v2_index": str(v2_index),
        "test_size": args.test_size,
        "seed": args.seed,
        "test_examples": len(records),
        "labeled_context_questions": sum(
            bool(row["gold_context_id"]) for row in records
        ),
        "answerable_questions": sum(row["has_answer"] for row in records),
        "device": str(device),
        "threshold_override": args.threshold,
        "margin_override": args.margin,
        "v3_min_score": args.min_score,
        "offline": args.offline,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "note": (
            "Las métricas de ranking usan el único context_id Gold anotado por "
            "pregunta. answer_string_hit_rate es una comprobación literal "
            "normalizada, no una evaluación semántica. v3 comparte el retrieval "
            "local de v2."
        ),
    }
    (args.output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(args.output, retrieval_summary, fallback_summary, config)

    print("\n=== LOCAL RANKING ===")
    print(json.dumps(retrieval_summary, ensure_ascii=False, indent=2))
    print("\n=== END-TO-END FALLBACK ===")
    print(json.dumps(fallback_summary, ensure_ascii=False, indent=2))
    print(f"\nInforme guardado en: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
