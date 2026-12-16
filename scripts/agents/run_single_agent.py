"""Run and evaluate the single-agent RAG baseline on the test split."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.infer_and_evaluate import (  # noqa: E402
    evaluate_by_answer_status,
    generate_prediction,
    load_model,
)
from src.agents.single_agent import SingleAgent  # noqa: E402
from src.preprocess.preprocess import prepare_dataset  # noqa: E402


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
    """Adapt either local ContextRetriever implementation to the agent API."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    def retrieve(self, question: str) -> dict[str, Any]:
        result = self.retriever.retrieve(question)
        if result:
            return result
        return {
            "context": "", "context_id": None, "score": 0.0, "source": "none"
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa el baseline single-agent sobre el split de test."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Ruta opcional a un adaptador LoRA.")
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data" / "questions_train.json"
    )
    parser.add_argument(
        "--contexts", type=Path, default=ROOT / "data" / "contexts.json"
    )
    parser.add_argument(
        "--context-mode",
        choices=("retrieved", "original", "none"),
        default="retrieved",
        help="Usar contexto recuperado, contexto gold del dataset o ningún contexto.",
    )
    parser.add_argument(
        "--retriever",
        choices=(
            "legacy", "current", "local", "fallback_v3", "local_v2", "fallback",
            "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
            "iterative", "parent_child", "context_compression", "agentic",
        ),
        default="legacy",
        help="Estrategia de recuperación que se evaluará.",
    )
    parser.add_argument(
        "--context-index",
        type=Path,
        default=ROOT / "models" / "context_embeddings.pt",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("zero-shot", "few-shot"),
        default="zero-shot",
        help="Prompt básico o few-shot con ejemplos extraídos del train split.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        help="Prompt personalizado. Por defecto se elige según --prompt-mode.",
    )
    parser.add_argument(
        "--few-shot-examples",
        type=int,
        default=4,
        help="Número de ejemplos few-shot tomados exclusivamente del train split.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "agents" / "single_agent",
    )
    return parser.parse_args()


def load_splits(
    questions_path: Path,
    contexts_path: Path,
    test_size: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return reproducible train/test splits using the shared evaluation split."""
    dataset = prepare_dataset(str(questions_path), str(contexts_path))
    train_data, test_data = train_test_split(
        dataset,
        test_size=test_size,
        random_state=seed,
    )
    return list(train_data), list(test_data)


def build_system_prompt(
    prompt_path: Path,
    prompt_mode: str,
    train_data: list[dict[str, Any]],
    n_examples: int,
    seed: int,
) -> str:
    template = prompt_path.read_text(encoding="utf-8").strip()
    if prompt_mode == "zero-shot":
        return template

    eligible = [
        item for item in train_data
        if item.get("has_answer")
        and item.get("has_context")
        and item.get("question")
        and item.get("answer")
        and item.get("context")
    ]
    if n_examples <= 0:
        raise ValueError("--few-shot-examples debe ser mayor que cero.")
    if len(eligible) < n_examples:
        raise ValueError(
            f"Se solicitaron {n_examples} ejemplos few-shot, pero solo hay "
            f"{len(eligible)} ejemplos respondibles con contexto en train."
        )

    # Deterministic sampling, isolated from the test split to prevent leakage.
    examples = random.Random(seed).sample(eligible, n_examples)
    replacements: dict[str, str] = {}
    for index, example in enumerate(examples, start=1):
        replacements[f"example_{index}_context"] = example["context"]
        replacements[f"example_{index}_question"] = example["question"]
        replacements[f"example_{index}_answer"] = example["answer"]

    for key, value in replacements.items():
        template = template.replace("{" + key + "}", value)

    # The stock prompt has four example slots. Clear unused slots when the
    # caller requests fewer examples, rather than leaving raw placeholders.
    for index in range(n_examples + 1, 5):
        for field in ("context", "question", "answer"):
            template = template.replace(
                "{" + f"example_{index}_{field}" + "}", ""
            )

    unresolved = [
        f"example_{index}_{field}"
        for index in range(1, n_examples + 1)
        for field in ("context", "question", "answer")
        if "{" + f"example_{index}_{field}" + "}" in template
    ]
    if unresolved:
        raise ValueError(
            "El prompt no contiene placeholders suficientes para "
            f"{n_examples} ejemplos: {', '.join(unresolved)}"
        )
    return template


def build_retriever(
    retriever_name: str,
    index_path: Path,
    device: torch.device,
) -> SingleContextRetriever:
    from src.training.finetuning import create_retriever

    aliases = {"legacy": "local", "current": "local_v2"}
    retriever = create_retriever(
        aliases.get(retriever_name, retriever_name), index_path, device
    )
    return SingleContextRetriever(retriever)


class GoldContextRetriever:
    """Return the dataset-provided context for each question."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.contexts = {
            sample["question"]: sample.get("context") or ""
            for sample in samples
        }

    def retrieve(self, question: str) -> dict[str, Any]:
        context = self.contexts.get(question, "")
        return {
            "context": context,
            "context_id": "gold" if context else None,
            "score": None,
            "source": "gold" if context else "none",
        }


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("--max-length y --max-new-tokens deben ser positivos.")
    if args.prompt_mode == "few-shot" and args.few_shot_examples <= 0:
        raise ValueError("--few-shot-examples debe ser mayor que cero.")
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

    train_data, test_data = load_splits(
        args.questions, args.contexts, args.test_size, args.seed
    )
    prompt_path = args.prompt or (
        ROOT / "prompts" / (
            "few_shot.md" if args.prompt_mode == "few-shot" else "primer.md"
        )
    )
    if not prompt_path.is_file():
        raise FileNotFoundError(f"No existe el prompt: {prompt_path}")
    system_prompt = build_system_prompt(
        prompt_path,
        args.prompt_mode,
        train_data,
        args.few_shot_examples,
        args.seed,
    )

    retriever = None
    if args.context_mode == "retrieved":
        retriever = build_retriever(args.retriever, args.context_index, device)
    elif args.context_mode == "original":
        retriever = GoldContextRetriever(train_data + test_data)

    model, tokenizer = load_model(args.model, args.adapter, device)
    agent = SingleAgent(
        HuggingFaceGenerator(
            model, tokenizer, device, args.max_length, args.max_new_tokens
        ),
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
            "retriever": (
                args.retriever if args.context_mode == "retrieved"
                else args.context_mode
            ),
            "prompt_mode": args.prompt_mode,
            "retrieved_context_id": result.context_id,
            "retrieval_score": result.retrieval_score,
            "retrieval_source": result.retrieval_source,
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
    config.update({
        "device": str(device),
        "test_examples": len(test_data),
        "train_examples": len(train_data),
        "resolved_prompt": str(prompt_path),
        "few_shot_examples_used": (
            args.few_shot_examples if args.prompt_mode == "few-shot" else 0
        ),
    })
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
