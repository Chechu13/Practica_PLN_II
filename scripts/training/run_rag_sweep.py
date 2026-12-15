"""Compare RAG context strategies and aggregate their evaluation metrics."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "scripts" / "training" / "run_finetuning.py"
BASE_SCRIPT = ROOT / "scripts" / "agents" / "run_single_agent.py"
MODEL_REGISTRY = ROOT / "configs" / "finetuning_models.json"
DEFAULT_RESULTS_DIR = ROOT / "results" / "agents" / "rag_sweep"
DEFAULT_CSV = DEFAULT_RESULTS_DIR / "comparison.csv"

DEFAULT_SOURCES = (
    "gold", "local", "local_v2", "fallback", "fallback_v3", "none",
    "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
    "iterative", "parent_child", "context_compression", "agentic",
)
CONTROLLED_OPTIONS = {
    "--context-source", "--context-mode", "--retriever", "--output-dir",
    "--adapter", "--run-name", "--overwrite", "--list-models",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara estrategias RAG y genera un CSV consolidado de métricas.",
        epilog=(
            "Argumentos adicionales: finetune acepta --epochs 1 --prompt-strategy few; "
            "base acepta --device cuda --max-new-tokens 96 --prompt-mode zero-shot."
        ),
    )
    parser.add_argument("--model", default="qwen25-1.5b",
                        help="Alias definido en configs/finetuning_models.json.")
    parser.add_argument("--mode", choices=("finetune", "base"), default="finetune",
                        help="Entrenar un adaptador o evaluar el modelo base.")
    parser.add_argument("--sources", nargs="+", choices=DEFAULT_SOURCES,
                        default=list(DEFAULT_SOURCES),
                        help="Estrategias que se evaluarán.")
    parser.add_argument("--run-prefix", default=None,
                        help="Prefijo de los nombres de experimento.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Permite reemplazar resultados existentes.")
    parser.add_argument("--fail-fast", action="store_true",
                        help="Detiene el sweep en el primer experimento fallido.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Muestra comandos sin ejecutar inferencia ni entrenamiento.")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Genera el CSV desde resultados existentes, sin ejecutar experimentos.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                        help="Directorio raíz que contiene las carpetas de resultados.")
    parser.add_argument("--csv-output", type=Path, default=None,
                        help="Ruta del CSV consolidado. Por defecto: <results-dir>/comparison.csv.")
    args, extra_args = parser.parse_known_args()

    forbidden = [
        token for token in extra_args
        if token.split("=", 1)[0] in CONTROLLED_OPTIONS
    ]
    if forbidden:
        parser.error(
            "No pases " + ", ".join(sorted(set(forbidden)))
            + "; el script controla esas opciones."
        )
    if len(set(args.sources)) != len(args.sources):
        parser.error("--sources no puede contener fuentes duplicadas.")
    args.extra_args = extra_args
    return args


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("Se esperaba un objeto JSON.")
    return data


def _metric_fields(metrics: dict[str, Any], section: str) -> dict[str, Any]:
    values = metrics.get(section, {})
    if not isinstance(values, dict):
        values = {}
    prefix = section + "_"
    fields: dict[str, Any] = {}
    for key in ("exact_match", "f1_score", "bleu_score", "rouge_score",
                "total_evaluated"):
        fields[prefix + key] = values.get(key, "")
    return fields


def aggregate_results(results_dir: Path, csv_output: Path) -> int:
    """Flatten every metrics.json below results_dir into one comparable CSV."""
    if not results_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de resultados: {results_dir}")

    columns = [
        "experiment", "model", "adapter", "mode", "context_mode", "retriever",
        "prompt_mode", "test_size", "seed", "device",
        "overall_exact_match", "overall_f1_score", "overall_bleu_score",
        "overall_rouge_score", "overall_total_evaluated",
        "answerable_exact_match", "answerable_f1_score", "answerable_bleu_score",
        "answerable_rouge_score", "answerable_total_evaluated",
        "unanswerable_exact_match", "unanswerable_f1_score",
        "unanswerable_bleu_score", "unanswerable_rouge_score",
        "unanswerable_total_evaluated", "metrics_file",
    ]
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []

    for metrics_path in sorted(results_dir.rglob("metrics.json")):
        if metrics_path.resolve() == csv_output.resolve():
            continue
        experiment_dir = metrics_path.parent
        config_path = experiment_dir / "experiment_config.json"
        try:
            metrics = _read_json(metrics_path)
            config = _read_json(config_path) if config_path.exists() else {}
            row: dict[str, Any] = {
                "experiment": experiment_dir.name,
                "model": config.get("model", ""),
                "adapter": config.get("adapter", ""),
                "mode": "base" if config.get("adapter") in (None, "") else "finetune",
                "context_mode": config.get("context_mode", ""),
                "retriever": config.get("retriever", ""),
                "prompt_mode": config.get("prompt_mode", ""),
                "test_size": config.get("test_size", ""),
                "seed": config.get("seed", ""),
                "device": config.get("device", ""),
                "metrics_file": metrics_path.as_posix(),
            }
            for section in ("overall", "answerable", "unanswerable"):
                row.update(_metric_fields(metrics, section))
            if not any(row.get("overall_" + key) != "" for key in
                       ("f1_score", "exact_match", "bleu_score", "rouge_score")):
                raise ValueError("No se encontraron métricas globales reconocibles.")
            rows.append(row)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
            skipped.append(f"{metrics_path}: {error}")

    csv_output.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV comparativo: {csv_output}")
    print(f"Experimentos incluidos: {len(rows)}")
    if skipped:
        print(f"Resultados omitidos: {len(skipped)}")
        for item in skipped:
            print(f"  - {item}")
    return len(rows)


def main() -> int:
    args = parse_args()
    csv_output = args.csv_output or args.results_dir / "comparison.csv"

    if args.aggregate_only:
        count = aggregate_results(args.results_dir, csv_output)
        return 0 if count else 1

    prefix = args.run_prefix or args.model
    registry = json.loads(MODEL_REGISTRY.read_text(encoding="utf-8"))
    if args.model not in registry:
        raise ValueError("Modelo desconocido: " + args.model)
    model_id = registry[args.model]["model_id"]
    if Path(prefix).name != prefix or prefix in {"", ".", ".."}:
        raise ValueError("--run-prefix debe ser un nombre simple, sin rutas.")

    failures: list[tuple[str, int]] = []
    completed_sources: list[str] = []
    attempted = 0
    total = len(args.sources)

    for index, source in enumerate(args.sources, start=1):
        run_name = f"{prefix}-rag-{source}"
        if args.mode == "finetune":
            command = [
                sys.executable, str(TRAIN_SCRIPT), "--model", args.model,
                "--context-source", source, "--run-name", run_name,
                *args.extra_args,
            ]
            if args.overwrite:
                command.append("--overwrite")
        else:
            context_mode = (
                "original" if source == "gold"
                else "none" if source == "none"
                else "retrieved"
            )
            output_dir = args.results_dir / run_name
            command = [
                sys.executable, str(BASE_SCRIPT), "--model", model_id,
                "--context-mode", context_mode, "--output-dir", str(output_dir),
            ]
            if context_mode == "retrieved":
                command.extend(["--retriever", source])
            command.extend(args.extra_args)
            if output_dir.exists() and not args.dry_run:
                if not args.overwrite:
                    raise FileExistsError(
                        f"Ya existen resultados para {run_name}. "
                        "Usa --overwrite o cambia --run-prefix."
                    )
                shutil.rmtree(output_dir)

        print(
            f"\n{'=' * 72}\n"
            f"[{index}/{total}] Modo: {args.mode} | Modelo: {args.model} | "
            f"Contexto: {source}\nExperimento: {run_name}\n{'=' * 72}",
            flush=True,
        )
        print("Comando:", " ".join(
            f'"{part}"' if " " in part else part for part in command
        ), flush=True)

        if args.dry_run:
            continue

        attempted += 1
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            failures.append((source, completed.returncode))
            print(f"ERROR: {source} terminó con código {completed.returncode}.", flush=True)
            if args.fail_fast:
                break
        else:
            completed_sources.append(source)
            print(f"OK: {source} completado.", flush=True)

    if args.dry_run:
        print("\nDry run completado: no se ha ejecutado ningún experimento.")
        return 0

    print(f"Modo: {args.mode}")
    print("\nResumen del sweep")
    print(f"Intentados: {attempted}/{total}")
    print(f"Completados: {len(completed_sources)}")
    print(f"Fallidos: {len(failures)}")
    for source, return_code in failures:
        print(f"  - {source}: código {return_code}")

    # Consolidate all available runs in the results directory, including
    # experiments from previous sweeps that were not part of this invocation.
    aggregate_results(args.results_dir, csv_output)
    return 1 if failures else 0

