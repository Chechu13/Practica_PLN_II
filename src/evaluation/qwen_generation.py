"""Shared deterministic generation evaluation for Qwen2.5 experiments."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import torch

from src.evaluate import evaluate_predictions

ROOT = Path(__file__).resolve().parents[2]
RANKINGS_PATH = ROOT / "results" / "rag_audit_2026-10-29" / "rankings.jsonl"

def load_frozen_splits(
    dataset: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Reuse the stratified FIT/DEV/TEST split produced by audit_retrieval.py."""
    if not RANKINGS_PATH.exists():
        raise FileNotFoundError(
            f"No existe {RANKINGS_PATH}. Ejecuta primero "
            "scripts/experiments/audit_retrieval.py."
        )
    records = [
        json.loads(line)
        for line in RANKINGS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != len(dataset):
        raise ValueError(
            f"El ranking contiene {len(records)} registros y el dataset "
            f"{len(dataset)}. Regenera la auditoría."
        )
    splits: dict[str, list[dict]] = {"fit": [], "dev": [], "test": []}
    for record in records:
        index = int(record["index"])
        if index < 0 or index >= len(dataset):
            raise ValueError(
                f"Índice fuera de rango en rankings.jsonl: {index}"
            )
        sample = dataset[index]
        if sample["question"] != record["question"]:
            raise ValueError(
                f"La pregunta del índice {index} no coincide "
                "con rankings.jsonl."
            )
        split = record.get("split")
        if split not in splits:
            raise ValueError(f"Partición desconocida: {split}")
        splits[split].append(sample)
    if any(not rows for rows in splits.values()):
        raise ValueError("FIT, DEV y TEST deben contener ejemplos.")
    return splits["fit"], splits["dev"], splits["test"]

def evaluate_generation(
    model: Any,
    tokenizer: Any,
    prompts_and_references: list[dict[str, str]],
    output_dir: Path,
    *,
    max_new_tokens: int = 64,
    max_input_tokens: int = 384,
) -> dict:
    """Greedy-decode each TEST prompt and persist predictions plus aggregate metrics."""
    if not prompts_and_references:
        raise ValueError("No hay ejemplos de TEST para evaluar.")
    device = next(model.parameters()).device
    old_truncation_side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"
    was_training = model.training
    model.eval()
    old_use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    predictions = []
    try:
        with torch.inference_mode():
            for index, item in enumerate(prompts_and_references, start=1):
                encoded = tokenizer(
                    item["prompt"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_input_tokens,
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                prompt_length = encoded["input_ids"].shape[1]
                prediction = tokenizer.decode(
                    output[0, prompt_length:], skip_special_tokens=True
                ).strip()
                predictions.append({
                    "index": index - 1,
                    "prompt": item["prompt"],
                    "prediction": prediction,
                    "reference": item["reference"],
                })
                if index % 10 == 0 or index == len(prompts_and_references):
                    print(
                        f"Evaluación TEST: {index}/{len(prompts_and_references)}",
                        flush=True,
                    )
    finally:
        if old_use_cache is not None:
            model.config.use_cache = old_use_cache
        model.train(was_training)
        tokenizer.truncation_side = old_truncation_side
    metrics = evaluate_predictions(predictions)
    metrics["decoding"] = "greedy"
    metrics["max_new_tokens"] = max_new_tokens
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Métricas TEST: " + json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics
