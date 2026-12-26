"""Evaluate the autonomous five-agent LangGraph pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.run_outputs import (  # noqa: E402
    check_output_dir,
    describe_packages,
    run_evaluation,
)
from scripts.agents.run_single_agent import (  # noqa: E402
    HuggingFaceGenerator,
    add_comparison_arguments,
    add_pilot_argument,
    build_retriever,
    check_web_cache,
    describe_code_version,
    describe_model,
    load_splits,
    select_evaluation_data,
)
from scripts.experiments.infer_and_evaluate import load_model  # noqa: E402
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
    add_pilot_argument(parser)
    add_comparison_arguments(parser)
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
    evaluated_split, evaluation_data = select_evaluation_data(
        train_data, test_data, args.pilot_train_examples
    )
    check_web_cache(evaluated_split, args.web_cache)
    check_output_dir(args.output_dir)
    code_version = describe_code_version()
    retriever = build_retriever(
        args.retriever, args.context_index, device, args.web_cache
    )
    model, tokenizer = load_model(
        args.model, args.adapter, device, args.load_in_4bit
    )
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

    config = vars(args).copy()
    config.update({
        "device_resolved": str(device),
        "train_examples": len(train_data),
        "test_examples": len(test_data),
        "evaluated_split": evaluated_split,
        "evaluated_examples": len(evaluation_data),
        "web_cache_used": args.web_cache is not None,
        **describe_model(model, args.model, args.load_in_4bit),
        **code_version,
        "package_versions": describe_packages(),
        "architecture": "five_autonomous_agents_langgraph",
        # Cada agente lleva su prompt en el código, no en prompts/.
        "resolved_prompt": "src/agents/multi_agent/pipeline.py",
        "roles": ["planner", "step_definer", "extractor", "synthesizer", "validator"],
    })

    def answer_question(question: str) -> dict[str, Any]:
        result = pipeline.run(question)
        return {
            "prediction": result["answer"],
            "retriever": args.retriever,
            "evidence": result["evidence"],
            "validation": result["validation"],
            "trace": result["trace"],
            "invalid_json_calls": result["invalid_json_calls"],
        }

    run_evaluation(
        evaluation_data, answer_question, llm, retriever, args.output_dir, config
    )


if __name__ == "__main__":
    main()
