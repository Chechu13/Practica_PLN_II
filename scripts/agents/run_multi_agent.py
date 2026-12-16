"""Evaluate the autonomous five-agent LangGraph pipeline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.run_single_agent import (  # noqa: E402
    HuggingFaceGenerator,
    build_retriever,
    load_splits,
)
from scripts.experiments.infer_and_evaluate import (  # noqa: E402
    evaluate_by_answer_status,
    load_model,
)
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa la arquitectura autónoma de cinco agentes."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Adaptador LoRA/QLoRA opcional.")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions_train.json")
    parser.add_argument("--contexts", type=Path, default=ROOT / "data" / "contexts.json")
    parser.add_argument("--context-index", type=Path, default=ROOT / "models" / "context_embeddings.pt")
    parser.add_argument("--retriever", default="fallback_v3")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-extractor-queries", type=int, default=2)
    parser.add_argument("--max-validation-retries", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "agents" / "multi_agent")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if min(args.max_steps, args.max_extractor_queries) < 1:
        raise ValueError("Los límites de pasos y consultas deben ser positivos.")
    if args.max_validation_retries < 0:
        raise ValueError("--max-validation-retries no puede ser negativo.")
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Los límites de tokens deben ser positivos.")
    if not args.context_index.is_file():
        raise FileNotFoundError(f"No existe el índice: {args.context_index}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero CUDA no está disponible.")

    train_data, test_data = load_splits(
        args.questions, args.contexts, args.test_size, args.seed
    )
    retriever = build_retriever(args.retriever, args.context_index, device)
    model, tokenizer = load_model(args.model, args.adapter, device)
    llm = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens
    )
    pipeline = MultiAgentPipeline(
        llm,
        retriever,
        max_steps=args.max_steps,
        max_extractor_queries=args.max_extractor_queries,
        max_validation_retries=args.max_validation_retries,
    )

    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(test_data, start=1):
        started = time.perf_counter()
        result = pipeline.run(sample["question"])
        rows.append({
            "question": sample["question"],
            "reference": sample["answer"],
            "prediction": result["answer"],
            "has_answer": sample["has_answer"],
            "retriever": args.retriever,
            "latency_seconds": round(time.perf_counter() - started, 4),
            "evidence": result["evidence"],
            "validation": result["validation"],
            "trace": result["trace"],
        })
        print(f"[{index}/{len(test_data)}] {result['answer'][:100]}")

    metrics = evaluate_by_answer_status(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = vars(args).copy()
    config.update({
        "device_resolved": str(device),
        "train_examples": len(train_data),
        "test_examples": len(test_data),
        "architecture": "five_autonomous_agents_langgraph",
        "roles": ["planner", "step_definer", "extractor", "synthesizer", "validator"],
    })
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
