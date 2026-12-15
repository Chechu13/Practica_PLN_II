"""Configurable supervised fine-tuning (LoRA/QLoRA) and automatic evaluation.

Training and inference share the same prompt renderer and context truncation
policy so the system message and question are never silently truncated.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_REGISTRY_PATH = ROOT / "configs" / "finetuning_models.json"
PROMPTS_DIR = ROOT / "prompts"
DEFAULT_QUESTIONS = ROOT / "data" / "questions_train.json"
DEFAULT_CONTEXTS = ROOT / "data" / "contexts.json"
DEFAULT_INDEX = ROOT / "models" / "context_embeddings.pt"
MODEL_OUTPUT_DIR = ROOT / "models" / "finetuning"
RESULT_OUTPUT_DIR = ROOT / "results" / "finetuning"

PROMPT_FILES = {
    ("controlled", "zero"): "controlled_zero.md",
    ("controlled", "one"): "controlled_one.md",
    ("controlled", "few"): "controlled_few.md",
    ("reasoning", "zero"): "controlled_zero_reasoning.md",
    ("reasoning", "one"): "controlled_one_reasoning.md",
    ("reasoning", "few"): "controlled_few_reasoning.md",
}

def load_registry() -> dict[str, dict[str, Any]]:
    with MODEL_REGISTRY_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute project EM/F1/BLEU/ROUGE plus abstention and latency diagnostics."""
    from src.evaluate import evaluate_predictions

    answerable = [row for row in rows if row["has_answer"]]
    unanswerable = [row for row in rows if not row["has_answer"]]
    metrics = {
        "overall": evaluate_predictions(rows),
        "answerable": evaluate_predictions(answerable),
        "unanswerable": evaluate_predictions(unanswerable),
    }
    empty_predictions = sum(not row["prediction"].strip() for row in rows)
    correct_abstentions = sum(
        not row["has_answer"] and not row["prediction"].strip()
        for row in rows
    )
    metrics["diagnostics"] = {
        "abstention_rate_pct": round(100 * empty_predictions / max(1, len(rows)), 2),
        "correct_abstentions": correct_abstentions,
        "unanswerable_count": len(unanswerable),
        "unanswerable_abstention_rate_pct": round(
            100 * correct_abstentions / max(1, len(unanswerable)), 2
        ),
        "mean_generation_seconds": round(
            sum(row["generation_seconds"] for row in rows) / max(1, len(rows)), 4
        ),
        "mean_generated_tokens": round(
            sum(row["generated_tokens"] for row in rows) / max(1, len(rows)), 2
        ),
    }
    return metrics


def render_messages(
    tokenizer: Any, system_prompt: str, question: str, context: str
) -> str:
    user_content = (
        f"Context:\n{context or 'No context is available.'}"
        f"\n\nQuestion: {question}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        f"{system_prompt}\n\n{user_content}\n\nAnswer:"
    )


def encode_prompt(
    tokenizer: Any,
    system_prompt: str,
    question: str,
    context: str,
    max_input_tokens: int,
) -> tuple[list[int], str, bool]:
    """Truncate only context; preserve system instructions and the full question."""
    empty_rendered = render_messages(tokenizer, system_prompt, question, "")
    empty_ids = tokenizer(
        empty_rendered, add_special_tokens=False
    )["input_ids"]
    if len(empty_ids) > max_input_tokens:
        raise ValueError(
            "Las instrucciones y la pregunta superan el presupuesto de entrada "
            f"({len(empty_ids)} > {max_input_tokens} tokens). Reduce el prompt "
            "few-shot/one-shot o aumenta --max-seq-length."
        )

    original_context = context or ""
    if not original_context:
        return list(empty_ids), "", False

    context_ids = tokenizer(
        original_context, add_special_tokens=False
    )["input_ids"]
    budget = max_input_tokens - len(empty_ids)
    truncated = len(context_ids) > budget
    if truncated:
        context_ids = context_ids[:budget]

    candidate_context = tokenizer.decode(
        context_ids, skip_special_tokens=True
    )
    rendered = render_messages(
        tokenizer, system_prompt, question, candidate_context
    )
    input_ids = tokenizer(
        rendered, add_special_tokens=False
    )["input_ids"]

    # Chat-template boundary tokenization can make the combined sequence a
    # few tokens longer than the separately tokenized estimate.
    while len(input_ids) > max_input_tokens and context_ids:
        overflow = len(input_ids) - max_input_tokens
        context_ids = context_ids[: max(0, len(context_ids) - max(overflow, 1))]
        candidate_context = tokenizer.decode(
            context_ids, skip_special_tokens=True
        )
        rendered = render_messages(
            tokenizer, system_prompt, question, candidate_context
        )
        input_ids = tokenizer(
            rendered, add_special_tokens=False
        )["input_ids"]
        truncated = True

    if len(input_ids) > max_input_tokens:
        raise ValueError("No se pudo ajustar la entrada sin truncar la pregunta.")
    return list(input_ids), candidate_context, truncated


def select_demonstrations(samples: list[dict[str, Any]], count: int) -> list[dict[str, str]]:
    if count == 0:
        return []
    answerable = [
        item for item in samples
        if item.get("has_answer") and item.get("answer")
    ]
    unanswerable = [item for item in samples if not item.get("has_answer")]
    required_answerable = min(count, 3)
    if len(answerable) < required_answerable:
        raise ValueError(
            f"Se necesitan al menos {required_answerable} ejemplos respondibles "
            f"en train; solo hay {len(answerable)}."
        )

    selected = [min(answerable, key=lambda x: len(x["answer"].split()))]
    if len(selected) < count:
        remaining = [x for x in answerable if x not in selected]
        selected.append(min(
            remaining,
            key=lambda x: abs(len(x["answer"].split()) - 4),
        ))
    if len(selected) < count:
        remaining = [x for x in answerable if x not in selected]
        selected.append(max(remaining, key=lambda x: len(x["answer"].split())))
    if len(selected) < count and unanswerable:
        selected.append(unanswerable[0])
    while len(selected) < count:
        remaining = [x for x in answerable if x not in selected]
        if not remaining:
            raise ValueError(
                f"No hay {count} demostraciones disponibles en la partición train."
            )
        selected.append(remaining[0])

    return [
        {
            "question": item["question"],
            "context": item.get("context") or "",
            "answer": item.get("answer") or "",
        }
        for item in selected[:count]
    ]

def build_system_prompt(
    prompt_family: str,
    prompt_strategy: str,
    examples: list[dict[str, str]],
    tokenizer: Any,
    max_demo_context_tokens: int,
) -> str:
    prompt_file = PROMPT_FILES[(prompt_family, prompt_strategy)]
    template = (PROMPTS_DIR / prompt_file).read_text(encoding="utf-8").strip()
    if prompt_strategy == "zero":
        return template

    prepared = []
    for example in examples:
        context_ids = tokenizer(
            example["context"], add_special_tokens=False
        )["input_ids"][:max_demo_context_tokens]
        prepared.append({
            **example,
            "context": tokenizer.decode(context_ids, skip_special_tokens=True),
        })

    if prompt_strategy == "one":
        example = prepared[0]
        return template.format(
            example_context=example["context"],
            example_question=example["question"],
            example_answer=example["answer"],
        )

    values: dict[str, str] = {}
    for index, example in enumerate(prepared[:4], start=1):
        values[f"example_{index}_context"] = example["context"]
        values[f"example_{index}_question"] = example["question"]
        values[f"example_{index}_answer"] = example["answer"]
    try:
        return template.format(**values)
    except KeyError as exc:
        raise ValueError(
            f"Falta el marcador {exc} en la plantilla {prompt_file}."
        ) from exc


class QADataset(Dataset):
    def __init__(
        self,
        samples: list[dict[str, Any]],
        tokenizer: Any,
        system_prompt: str,
        max_input_tokens: int,
        max_target_tokens: int,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_input_tokens = max_input_tokens
        self.max_target_tokens = max_target_tokens
        self.truncations = 0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        sample = self.samples[index]
        prompt_ids, _, truncated = encode_prompt(
            self.tokenizer,
            self.system_prompt,
            sample["question"],
            sample.get("context") or "",
            self.max_input_tokens,
        )
        self.truncations += int(truncated)
        answer_ids = self.tokenizer(
            sample.get("answer") or "",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_target_tokens,
        )["input_ids"]
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("El tokenizer no define eos_token_id.")
        return {
            "input_ids": prompt_ids + list(answer_ids) + [eos_id],
            "labels": [-100] * len(prompt_ids) + list(answer_ids) + [eos_id],
        }


def collate_batch(
    batch: list[dict[str, list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    max_length = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, masks = [], [], []
    for item in batch:
        padding = max_length - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * padding)
        labels.append(item["labels"] + [-100] * padding)
        masks.append([1] * len(item["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
    }


def create_retriever(kind: str, index_path: Path, device: torch.device) -> Any:
    if kind == "none":
        return None
    if not index_path.is_file():
        raise FileNotFoundError(
            f"No existe el índice {index_path}. Ejecuta scripts/create_context_embeddings.py."
        )
    if kind == "local":
        from src.retrieval.context_retriever import ContextRetriever
        return ContextRetriever(str(index_path), device=device)
    if kind == "local_v2":
        from src.retrieval.v2.context_retriever import ContextRetriever
        return ContextRetriever(str(index_path), device=device, use_cross_encoder=True)
    if kind in {
        "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
        "iterative", "parent_child", "context_compression", "agentic",
    }:
        from src.retrieval.advanced_retrievers import (
            AgenticRetriever, BM25Retriever, ContextualCompressionRetriever,
            HybridReranker, HybridRRF, HyDERetriever, IterativeRetriever,
            MultiQueryRetriever, ParentChildRetriever,
        )
        retrievers = {
            "bm25": BM25Retriever,
            "hybrid_rrf": HybridRRF,
            "hybrid_rerank": HybridReranker,
            "multi_query": MultiQueryRetriever,
            "hyde": HyDERetriever,
            "iterative": IterativeRetriever,
            "parent_child": ParentChildRetriever,
            "context_compression": ContextualCompressionRetriever,
            "agentic": AgenticRetriever,
        }
        return retrievers[kind](str(index_path), device=device)
    if kind == "fallback":
        from src.retrieval.v2.fallback_retriever import FallbackRetriever
        return FallbackRetriever(
            str(index_path), device=device, threshold=0.60, margin=0.03
        )
    if kind == "fallback_v3":
        from src.retrieval.v3.fallback_retriever import FallbackRetriever
        return FallbackRetriever(
            str(index_path),
            device=device,
            threshold=0.60,
            margin=0.03,
            min_score=0.35,
            use_cross_encoder=True,
        )
    raise ValueError(f"Retriever desconocido: {kind}")


def apply_context_source(
    samples: list[dict[str, Any]], context_source: str, retriever: Any
) -> list[dict[str, Any]]:
    prepared = []
    for index, sample in enumerate(samples, start=1):
        item = dict(sample)
        if context_source == "gold":
            item["context_source"] = "gold" if item.get("context") else "none"
            item["context_id"] = None
            item["retrieval_score"] = None
        elif context_source == "none":
            item["context"] = ""
            item["context_source"] = "none"
            item["context_id"] = None
            item["retrieval_score"] = None
        else:
            try:
                result = retriever.retrieve(item["question"])
                result = result or {}
                item["context"] = result.get("context") or ""
                item["context_id"] = result.get("context_id")
                item["retrieval_score"] = result.get("score")
                item["context_source"] = result.get("source", context_source)
            except Exception as exc:  # network providers can fail independently
                item["context"] = ""
                item["context_id"] = None
                item["retrieval_score"] = None
                item["context_source"] = "retrieval_error"
                item["retrieval_error"] = f"{type(exc).__name__}: {exc}"
        prepared.append(item)
        if index % 25 == 0 or index == len(samples):
            print(f"Contextos preparados: {index}/{len(samples)}", flush=True)
    return prepared



def filter_training_samples(
    samples: list[dict[str, Any]], context_source: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Avoid supervising an answer when a context-based run has no evidence."""
    if context_source == "none":
        return samples, []
    kept = []
    excluded = []
    for sample in samples:
        if sample.get("has_answer") and not sample.get("context"):
            excluded.append({
                "question": sample["question"],
                "answer": sample.get("answer") or "",
                "reason": "answerable_without_context",
            })
        else:
            kept.append(sample)
    return kept, excluded


def load_model(
    model_id: str,
    method: str,
    target_modules: list[str],
    device: torch.device,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> tuple[Any, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("El tokenizer debe definir pad_token_id y eos_token_id.")

    if method == "qlora":
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA requiere CUDA; no se hará fallback a LoRA.")
        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            torch_dtype=compute_dtype,
            device_map={"": device.index or 0},
        )
        available = {
            name.rsplit(".", 1)[-1]
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        missing = set(target_modules) - available
        if missing:
            raise RuntimeError(
                f"El modelo no expone los módulos LoRA configurados: {sorted(missing)}"
            )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
        model_info = {
            "quantization": "4-bit NF4",
            "compute_dtype": str(compute_dtype).replace("torch.", ""),
        }
    elif method == "lora":
        dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16 if device.type == "cuda" else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device)
        model_info = {
            "quantization": "none",
            "compute_dtype": str(dtype).replace("torch.", ""),
        }
    else:
        raise ValueError(f"Método de fine-tuning no soportado: {method}")

    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False
    language_model = getattr(model, "language_model", None)
    if language_model is not None and hasattr(language_model, "config"):
        language_model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model, {"tokenizer": tokenizer, **model_info}


def train_model(
    model: Any,
    dataset: QADataset,
    tokenizer: Any,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
    device: torch.device,
) -> list[dict[str, float]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )
    if not len(loader):
        raise ValueError("El conjunto de entrenamiento está vacío.")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    updates_per_epoch = math.ceil(len(loader) / gradient_accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * updates_per_epoch
    )
    history = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            window_start = ((step - 1) // gradient_accumulation_steps) * gradient_accumulation_steps
            window_size = min(
                gradient_accumulation_steps, len(loader) - window_start
            )
            (loss / window_size).backward()
            if step % gradient_accumulation_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item())
            if step % 25 == 0 or step == len(loader):
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {step}/{len(loader)} | Loss {loss.item():.4f}",
                    flush=True,
                )
        mean_loss = total_loss / len(loader)
        history.append({"epoch": epoch + 1, "mean_loss": mean_loss})
        print(f"Epoch {epoch + 1} | loss media: {mean_loss:.4f}", flush=True)
    return history


def evaluate_model(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, Any]],
    system_prompt: str,
    max_input_tokens: int,
    max_new_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows = []
    model.eval()
    model.config.use_cache = True
    language_model = getattr(model, "language_model", None)
    if language_model is not None and hasattr(language_model, "config"):
        language_model.config.use_cache = True
    for index, sample in enumerate(samples, start=1):
        input_ids, used_context, truncated = encode_prompt(
            tokenizer,
            system_prompt,
            sample["question"],
            sample.get("context") or "",
            max_input_tokens,
        )
        inputs = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
            "attention_mask": torch.ones(
                (1, len(input_ids)), dtype=torch.long, device=device
            ),
        }
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - started
        generated_ids = output[0, len(input_ids):]
        prediction = tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()
        rows.append({
            "question": sample["question"],
            "reference": sample.get("answer") or "",
            "prediction": prediction,
            "has_answer": bool(sample.get("has_answer")),
            "context_source": sample.get("context_source"),
            "retrieved_context_id": sample.get("context_id"),
            "retrieval_score": sample.get("retrieval_score"),
            "retrieval_error": sample.get("retrieval_error"),
            "input_tokens": len(input_ids),
            "context_truncated": truncated,
            "used_context": used_context,
            "generation_seconds": elapsed,
            "generated_tokens": len(generated_ids),
        })
        if index % 10 == 0 or index == len(samples):
            print(f"Evaluación: {index}/{len(samples)}", flush=True)
    return rows


def parse_args() -> argparse.Namespace:
    registry = load_registry()
    parser = argparse.ArgumentParser(
        description="Fine-tuning configurable LoRA/QLoRA con evaluación automática."
    )
    parser.add_argument("--list-models", action="store_true", help="Muestra los modelos registrados y termina.")
    parser.add_argument("--model", choices=sorted(registry), default="qwen25-1.5b")
    parser.add_argument("--method", choices=("lora", "qlora"), default=None)
    parser.add_argument("--prompt-strategy", choices=("zero", "one", "few"), default="zero")
    parser.add_argument("--prompt-family", choices=("controlled", "reasoning"), default="controlled")
    parser.add_argument("--context-source", choices=(
            "gold", "local", "local_v2", "fallback", "fallback_v3", "none",
            "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
            "iterative", "parent_child", "context_compression", "agentic",
        ), default="gold")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--contexts", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--context-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-target-tokens", type=int, default=96)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-demo-context-tokens", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = load_registry()
    if args.list_models:
        for key, spec in registry.items():
            print(f"{key}: {spec['model_id']} (método por defecto: {spec['default_method']})")
        return
    spec = registry[args.model]
    method = args.method or spec["default_method"]
    if spec.get("requires_cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{args.model} requiere una GPU CUDA.")
    if method == "qlora" and not torch.cuda.is_available():
        raise RuntimeError("QLoRA requiere CUDA; no se hará fallback automático.")

    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if args.max_seq_length <= max(args.max_target_tokens, args.max_new_tokens) + 8:
        raise ValueError("--max-seq-length debe dejar espacio para prompt y respuesta.")
    if min(args.max_new_tokens, args.max_target_tokens, args.epochs,
           args.batch_size, args.gradient_accumulation_steps,
           args.max_demo_context_tokens) <= 0:
        raise ValueError("Los límites de tokens, epochs y tamaños de batch deben ser positivos.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se ha solicitado CUDA, pero PyTorch no detecta ninguna GPU.")
    if method == "qlora" and device.type != "cuda":
        raise RuntimeError("QLoRA necesita que --device sea CUDA.")

    set_seed(args.seed)

    run_name = args.run_name or (
        f"{args.model}-{method}-{args.prompt_family}-{args.prompt_strategy}-"
        f"{args.context_source}-e{args.epochs}-lr{args.learning_rate:g}-seed{args.seed}"
    )
    if Path(run_name).name != run_name or run_name in {"", ".", ".."}:
        raise ValueError("--run-name debe ser un nombre de carpeta simple, sin rutas.")
    adapter_dir = MODEL_OUTPUT_DIR / run_name
    result_dir = RESULT_OUTPUT_DIR / run_name
    if (adapter_dir.exists() or result_dir.exists()) and not args.overwrite:
        raise FileExistsError(
            f"Ya existe el experimento {run_name}. Usa otro --run-name o --overwrite."
        )
    if args.overwrite:
        for output_path in (adapter_dir, result_dir):
            if output_path.exists():
                shutil.rmtree(output_path)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    from src.preprocess.preprocess import prepare_dataset

    dataset = prepare_dataset(str(args.questions), str(args.contexts))
    train_data, test_data = train_test_split(
        dataset, test_size=args.test_size, random_state=args.seed
    )
    retrieval_sources = {
        "local", "local_v2", "fallback", "fallback_v3", "bm25",
        "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
        "iterative", "parent_child", "context_compression", "agentic",
    }
    retriever = create_retriever(
        args.context_source if args.context_source in retrieval_sources else "none",
        args.context_index,
        device,
    )
    train_samples = apply_context_source(
        train_data, args.context_source, retriever
    )
    test_samples = apply_context_source(
        test_data, args.context_source, retriever
    )
    train_samples, excluded_train_samples = filter_training_samples(
        train_samples, args.context_source
    )
    if excluded_train_samples:
        print(
            "Ejemplos respondibles excluidos por no tener contexto: "
            f"{len(excluded_train_samples)}",
            flush=True,
        )
    if not train_samples:
        raise ValueError(
            "No quedan ejemplos de entrenamiento tras filtrar los casos "
            "respondibles sin contexto."
        )

    model = None
    tokenizer = None
    try:
        model, model_info = load_model(
            spec["model_id"], method, spec["target_modules"], device,
            args.lora_r, args.lora_alpha, args.lora_dropout,
        )
        tokenizer = model_info.pop("tokenizer")
        max_input_tokens = (
            args.max_seq_length
            - max(args.max_target_tokens, args.max_new_tokens)
            - 1
        )

        demo_count = {"zero": 0, "one": 1, "few": 4}[args.prompt_strategy]
        examples = (
            select_demonstrations(train_samples, demo_count)
            if demo_count else []
        )
        system_prompt = build_system_prompt(
            args.prompt_family, args.prompt_strategy, examples,
            tokenizer, args.max_demo_context_tokens,
        )
        (result_dir / "system_prompt.txt").write_text(
            system_prompt, encoding="utf-8"
        )
        save_json(result_dir / "demonstrations.json", examples)
        save_json(
            result_dir / "excluded_training_samples.json",
            excluded_train_samples,
        )

        train_dataset = QADataset(
            train_samples, tokenizer, system_prompt,
            max_input_tokens, args.max_target_tokens,
        )
        save_json(result_dir / "split_info.json", {
            "seed": args.seed,
            "dataset_size": len(dataset),
            "train_size": len(train_data),
            "effective_train_size": len(train_samples),
            "excluded_train_size": len(excluded_train_samples),
            "test_size": len(test_data),
            "test_used_for_training": False,
            "train_questions": [item["question"] for item in train_data],
            "test_questions": [item["question"] for item in test_data],
        })
        config = {
            "run_name": run_name,
            "model_key": args.model,
            "model_id": spec["model_id"],
            "method": method,
            "prompt_family": args.prompt_family,
            "prompt_strategy": args.prompt_strategy,
            "context_source": args.context_source,
            "seed": args.seed,
            "test_size": args.test_size,
            "max_seq_length": args.max_seq_length,
            "max_target_tokens": args.max_target_tokens,
            "max_new_tokens": args.max_new_tokens,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": spec["target_modules"],
            },
            "device": str(device),
            "adapter_dir": str(adapter_dir),
            **model_info,
        }
        save_json(result_dir / "experiment_config.json", config)

        training_started = time.perf_counter()
        history = train_model(
            model, train_dataset, tokenizer, args.epochs,
            args.learning_rate, args.batch_size,
            args.gradient_accumulation_steps, args.max_grad_norm, device,
        )
        training_seconds = time.perf_counter() - training_started
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        save_json(adapter_dir / "metadata.json", {
            **config,
            "training_history": history,
            "training_seconds": training_seconds,
            "training_context_truncations": train_dataset.truncations,
            "train_examples": len(train_samples),
            "excluded_train_examples": len(excluded_train_samples),
        })
        save_json(result_dir / "training_history.json", history)

        if not args.skip_evaluation:
            max_eval_input = max_input_tokens
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            rows = evaluate_model(
                model, tokenizer, test_samples, system_prompt,
                max_eval_input, args.max_new_tokens, device,
            )
            metrics = metric_summary(rows)
            save_json(result_dir / "predictions.json", rows)
            save_json(result_dir / "metrics.json", metrics)
            save_json(result_dir / "evaluation_summary.json", {
                "evaluated_examples": len(rows),
                "input_truncations": sum(row["context_truncated"] for row in rows),
                "retrieval_errors": sum(bool(row.get("retrieval_error")) for row in rows),
                "metrics": metrics,
            })
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"Adaptador: {adapter_dir}")
        print(f"Resultados: {result_dir}")
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        if retriever is not None:
            del retriever
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
