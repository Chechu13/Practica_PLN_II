"""Run and evaluate the single-agent RAG baseline on the test split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.infer_and_evaluate import (  # noqa: E402
    evaluate_by_answer_status,
    generate_prediction,
    load_model,
    load_test_data,
)
from src.agents.single_agent import SingleAgent  # noqa: E402
from src.retrieval.context_retriever import ContextRetriever  # noqa: E402


class HuggingFaceGenerator:
    """Adapt the project's existing Transformers inference to AnswerGenerator."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        max_length: int,
        max_new_tokens: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, context: str, system_prompt: str) -> str:
        answer, _, _ = generate_prediction(
            self.model,
            self.tokenizer,
            question,
            context,
            system_prompt,
            self.device,
            self.max_length,
            self.max_new_tokens,
        )
        return answer


class SingleContextRetriever:
    """Adapt the existing local ContextRetriever to the agent interface."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    def retrieve(self, question: str) -> dict[str, Any]:
        results = self.retriever.search(question, top_k=1)
        if results:
            return results[0]
        return {
            "context": "", "context_id": None, "score": 0.0, "source": "none"
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa el baseline single-agent sobre el split de test."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Ruta opcional a un adaptador LoRA.")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions_train.json")
    parser.add_argument("--contexts", type=Path, default=ROOT / "data" / "contexts.json")
    parser.add_argument("--context-mode", choices=("retrieved", "none"), default="retrieved")
    parser.add_argument("--context-index", type=Path, default=ROOT / "models" / "context_embeddings.pt")
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts" / "primer.md")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "agents" / "single_agent")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if not args.prompt.is_file():
        raise FileNotFoundError(f"No existe el prompt: {args.prompt}")
    if args.context_mode == "retrieved" and not args.context_index.is_file():
        raise FileNotFoundError(
            f"No existe el índice: {args.context_index}. "
            "Ejecuta antes scripts/create_context_embeddings.py."
        )

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible.")

    test_data = load_test_data(args.questions, args.contexts, args.test_size, args.seed)
    system_prompt = args.prompt.read_text(encoding="utf-8").strip()
    retriever = None
    if args.context_mode == "retrieved":
        local = ContextRetriever(str(args.context_index), device=device)
        retriever = SingleContextRetriever(local)

    model, tokenizer = load_model(args.model, args.adapter, device)
    agent = SingleAgent(
        HuggingFaceGenerator(model, tokenizer, device, args.max_length, args.max_new_tokens),
        retriever,
        system_prompt,
    )

    rows = []
    for index, sample in enumerate(test_data, start=1):
        result = agent.run(sample["question"])
        rows.append({
            "question": sample["question"],
            "reference": sample["answer"],
            "prediction": result.answer,
            "has_answer": sample["has_answer"],
            "context_mode": args.context_mode,
            "retrieved_context_id": result.context_id,
            "retrieval_score": result.retrieval_score,
        })
        print(f"[{index}/{len(test_data)}] {result.answer[:120]}")

    metrics = evaluate_by_answer_status(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = vars(args).copy()
    config["device"] = str(device)
    config["test_examples"] = len(test_data)
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
