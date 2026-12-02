"""Run every Qwen2.5 experiment below 3B sequentially.

Each experiment runs in its own Python process. When it exits, the process releases
its model, optimizer and CUDA allocations before the next experiment starts.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "results" / "all_qwen15_experiments"
SUMMARY_JSON = RUNS_DIR / "summary.json"
SUMMARY_CSV = RUNS_DIR / "summary.csv"

# All runs use the same Qwen2.5-1.5B-Instruct base model, seed and FIT/DEV/TEST
# partitions. Every prompt strategy is crossed with the four retriever variants.
RETRIEVERS = [
    "context_current",
    "context_legacy",
    "fallback_current",
    "fallback_legacy",
]

CONTROLLED_PROMPTS = ("zero", "one", "few")
REASONING_PROMPTS = (
    "zero_reasoning",
    "one_reasoning",
    "few_reasoning",
)


def build_experiments() -> list[dict]:
    experiments = []
    for prompt in CONTROLLED_PROMPTS:
        for retriever in RETRIEVERS:
            name = f"lora_{prompt}__{retriever}"
            result_dir = f"results/prompt_training_controlled_qwen15/{prompt}/{retriever}"
            adapter = (
                "models/prompt_training_controlled_qwen15/"
                f"qwen15_lora_controlled_{prompt}_{retriever}"
            )
            experiments.append({
                "name": name,
                "retriever": retriever,
                "command": [
                    "scripts/experiments/train_qwen15_controlled_prompt.py",
                    "--prompt", prompt,
                    "--retriever", retriever,
                ],
                "output": adapter,
                "test_metrics": f"{result_dir}/evaluation/test_metrics.json",
                "retrieval_stats": f"{result_dir}/retrieval_stats.json",
            })

    for prompt in REASONING_PROMPTS:
        for retriever in RETRIEVERS:
            name = f"reasoning_{prompt.removesuffix('_reasoning')}__{retriever}"
            result_dir = f"results/prompt_training_reasoning/{prompt}/{retriever}"
            adapter = (
                "models/prompt_training_reasoning/"
                f"qwen25_1.5b_lora_{prompt}_{retriever}"
            )
            experiments.append({
                "name": name,
                "retriever": retriever,
                "command": [
                    "scripts/experiments/train_qwen_reasoning_prompt.py",
                    "--prompt", prompt,
                    "--retriever", retriever,
                ],
                "output": adapter,
                "test_metrics": f"{result_dir}/evaluation/test_metrics.json",
                "retrieval_stats": f"{result_dir}/retrieval_stats.json",
            })

    # No-retrieval GRPO remains the control condition.
    experiments.append({
        "name": "grpo_no_retrieval",
        "retriever": "none",
        "command": [
            "src/training/train_grpo.py",
            "--output", "models/grpo_qwen15_no_retrieval",
        ],
        "output": "models/grpo_qwen15_no_retrieval",
        "test_metrics": (
            "models/grpo_qwen15_no_retrieval/evaluation/test_metrics.json"
        ),
    })

    for retriever in RETRIEVERS:
        output = f"models/grpo_rag_qwen15_{retriever}"
        experiments.append({
            "name": f"grpo_rag__{retriever}",
            "retriever": retriever,
            "command": [
                "src/training/train_grpo_rag.py",
                "--output", output,
                "--retriever", retriever,
                "--overwrite",
            ],
            "output": f"{output}/adapter",
            "test_metrics": f"{output}/evaluation/test_metrics.json",
            "retrieval_stats": f"{output}/retrieval_stats.json",
        })
    return experiments


EXPERIMENTS = build_experiments()


def extract_losses(log_text: str) -> dict:
    """Extract epoch losses from LoRA scripts and final trainer loss if present."""
    epoch_losses = re.findall(
        r"Epoch\s+(\d+)\s*\|\s*Loss media:\s*([0-9]+(?:\.[0-9]+)?)",
        log_text,
        flags=re.IGNORECASE,
    )
    trainer_losses = re.findall(
        r"""['"]loss['"]\s*:\s*([0-9]+(?:\.[0-9]+)?)""",
        log_text,
    )
    return {
        "epoch_losses": [
            {"epoch": int(epoch), "loss": float(loss)}
            for epoch, loss in epoch_losses
        ],
        "final_loss": (
            float(epoch_losses[-1][1]) if epoch_losses
            else float(trainer_losses[-1]) if trainer_losses
            else None
        ),
    }


def run_experiment(experiment: dict, index: int, total: int) -> dict:
    name = experiment["name"]
    command = [sys.executable, *experiment["command"]]
    log_path = RUNS_DIR / f"{name}.log"

    print(f"\n{'=' * 76}\n[{index}/{total}] {name}\n$ {' '.join(command)}\n{'=' * 76}", flush=True)
    started = time.perf_counter()
    try:
        # A separate process is deliberate: process termination is the strongest
        # guarantee that Python references, CUDA contexts and allocator state go away.
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        elapsed = time.perf_counter() - started
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        losses = extract_losses(log_text)
        metrics_path = ROOT / experiment["test_metrics"]
        test_metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if completed.returncode == 0 and metrics_path.exists() else None
        )
        retrieval_stats_path = (
            ROOT / experiment["retrieval_stats"]
            if experiment.get("retrieval_stats") else None
        )
        retrieval_stats = (
            json.loads(retrieval_stats_path.read_text(encoding="utf-8"))
            if (
                completed.returncode == 0
                and retrieval_stats_path is not None
                and retrieval_stats_path.exists()
            )
            else None
        )
        result = {
            "name": name,
            "retriever": experiment.get("retriever", "none"),
            "status": "success" if completed.returncode == 0 else "failed",
            "return_code": completed.returncode,
            "duration_seconds": round(elapsed, 2),
            "final_loss": losses["final_loss"],
            "test_metrics": test_metrics,
            "retrieval_stats": retrieval_stats,
            "epoch_losses": losses["epoch_losses"],
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "epochs": 3,
            "output": experiment["output"],
            "log": str(log_path.relative_to(ROOT)),
        }
        print(
            f"{result['status'].upper()} | {elapsed / 60:.1f} min"
            f" | final_loss={result['final_loss']}",
            flush=True,
        )
        if completed.returncode != 0:
            print(f"El experimento falló. Revisa: {log_path}", flush=True)
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "name": name,
            "retriever": experiment.get("retriever", "none"),
            "status": "failed",
            "return_code": None,
            "duration_seconds": round(elapsed, 2),
            "final_loss": None,
            "epoch_losses": [],
            "test_metrics": None,
            "retrieval_stats": None,
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "epochs": 3,
            "output": experiment["output"],
            "log": str(log_path.relative_to(ROOT)),
            "error": repr(exc),
        }


def write_summary(results: list[dict]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "parameter_count_billion": 1.5,
        "epochs": 3,
        "sequential_execution": True,
        "retriever_variants": RETRIEVERS,
        "comparison_design": (
            "6 prompt strategies x 4 retrievers + GRPO no-retrieval "
            "control + 4 GRPO-RAG variants"
        ),
        "total_experiments": len(results),
        "successful": sum(item["status"] == "success" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "total_duration_seconds": round(
            sum(item["duration_seconds"] for item in results), 2
        ),
        "experiments": results,
    }
    SUMMARY_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    columns = [
        "name", "retriever", "status", "duration_seconds", "final_loss",
        "test_exact_match", "test_f1_score", "test_bleu_score", "test_rouge_score",
        "fit_local_pct", "fit_web_pct", "fit_none_pct",
        "test_local_pct", "test_web_pct", "test_none_pct",
        "epochs", "model_id", "output", "log",
    ]
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in results:
            metrics = item.get("test_metrics") or {}
            row = {key: item.get(key) for key in columns}
            retrieval = item.get("retrieval_stats") or {}
            fit_sources = retrieval.get("fit", {}).get("source_percentages", {})
            test_sources = retrieval.get("test", {}).get("source_percentages", {})
            row.update({
                "test_exact_match": metrics.get("exact_match"),
                "test_f1_score": metrics.get("f1_score"),
                "test_bleu_score": metrics.get("bleu_score"),
                "test_rouge_score": metrics.get("rouge_score"),
                "fit_local_pct": fit_sources.get("local"),
                "fit_web_pct": fit_sources.get("web"),
                "fit_none_pct": fit_sources.get("none"),
                "test_local_pct": test_sources.get("local"),
                "test_web_pct": test_sources.get("web"),
                "test_none_pct": test_sources.get("none"),
            })
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compara los cuatro recuperadores en todas las variantes Qwen2.5-1.5B."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[item["name"] for item in EXPERIMENTS],
        help="Ejecuta solo los experimentos indicados.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Detiene la ejecución al primer experimento fallido.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra los comandos sin ejecutar entrenamientos.",
    )
    args = parser.parse_args()

    selected = [
        item for item in EXPERIMENTS
        if args.only is None or item["name"] in args.only
    ]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for index, item in enumerate(selected, start=1):
            print(f"{index}. {item['name']}: {sys.executable} {' '.join(item['command'])}")
        return 0

    print(
        f"Se ejecutarán {len(selected)} experimentos secuencialmente "
        "con Qwen2.5-1.5B-Instruct, 3 épocas y las variantes de retrieval seleccionadas.",
        flush=True,
    )
    results = []
    for index, experiment in enumerate(selected, start=1):
        result = run_experiment(experiment, index, len(selected))
        results.append(result)
        # Persist after every run so a machine restart does not lose the summary.
        write_summary(results)
        if result["status"] == "failed" and args.stop_on_error:
            break

    successes = sum(item["status"] == "success" for item in results)
    failures = sum(item["status"] == "failed" for item in results)
    print("\n" + "=" * 76)
    print(f"Finalizado: {successes} correctos | {failures} fallidos")
    print(f"Resumen JSON: {SUMMARY_JSON}")
    print(f"Resumen CSV:  {SUMMARY_CSV}")
    print(f"Logs individuales: {RUNS_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
