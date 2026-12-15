"""Run one independent fine-tuning experiment per configured context source.

The existing fine-tuning pipeline remains the single source of truth for
training. This script only orchestrates several sequential invocations.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "scripts" / "training" / "run_finetuning.py"

# Every source is an independent retrieval/context experiment. gold and none
# are controls; the remaining entries are actual retrieval strategies.
DEFAULT_SOURCES = (
    "gold", "local", "local_v2", "fallback", "fallback_v3", "none",
    "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
    "iterative", "parent_child", "context_compression", "agentic",
)
CONTROLLED_OPTIONS = {
    "--context-source",
    "--run-name",
    "--overwrite",
    "--list-models",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lanza entrenamientos independientes del mismo modelo, uno por "
            "cada estrategia de contexto/RAG."
        ),
        epilog=(
            "Los argumentos adicionales se reenvían a run_finetuning.py "
            "(por ejemplo: --epochs 1 --prompt-strategy few)."
        ),
    )
    parser.add_argument("--model", default="qwen25-1.5b")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=DEFAULT_SOURCES,
        default=list(DEFAULT_SOURCES),
        help="Estrategias que se entrenarán. Por defecto, todas las disponibles.",
    )
    parser.add_argument(
        "--run-prefix",
        default=None,
        help="Prefijo de los nombres de experimento y adaptador.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permite reemplazar los resultados existentes de este sweep.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Detiene el sweep en el primer entrenamiento fallido.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra los comandos sin ejecutar ningún entrenamiento.",
    )
    args, extra_args = parser.parse_known_args()

    forbidden = [
        token for token in extra_args
        if token.split("=", 1)[0] in CONTROLLED_OPTIONS
    ]
    if forbidden:
        parser.error(
            "No pases "
            + ", ".join(sorted(set(forbidden)))
            + "; el script controla esas opciones para mantener un "
            "experimento independiente por fuente."
        )

    args.extra_args = extra_args
    if len(set(args.sources)) != len(args.sources):
        parser.error("--sources no puede contener fuentes duplicadas.")
    return args


def main() -> int:
    args = parse_args()
    prefix = args.run_prefix or args.model
    if Path(prefix).name != prefix or prefix in {"", ".", ".."}:
        raise ValueError("--run-prefix debe ser un nombre simple, sin rutas.")

    failures: list[tuple[str, int]] = []
    completed_sources: list[str] = []
    attempted = 0
    total = len(args.sources)

    for index, source in enumerate(args.sources, start=1):
        run_name = f"{prefix}-rag-{source}"
        command = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model",
            args.model,
            "--context-source",
            source,
            "--run-name",
            run_name,
            *args.extra_args,
        ]
        if args.overwrite:
            command.append("--overwrite")

        print(
            f"\n{'=' * 72}\n"
            f"[{index}/{total}] Modelo: {args.model} | Contexto: {source}\n"
            f"Experimento: {run_name}\n"
            f"{'=' * 72}",
            flush=True,
        )
        print(
            "Comando:",
            " ".join(f'"{part}"' if " " in part else part
                     for part in command),
            flush=True,
        )

        if args.dry_run:
            continue

        attempted += 1
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            failures.append((source, completed.returncode))
            print(
                f"ERROR: {source} terminó con código {completed.returncode}.",
                flush=True,
            )
            if args.fail_fast:
                break
        else:
            completed_sources.append(source)
            print(f"OK: {source} completado.", flush=True)

    if args.dry_run:
        print("\nDry run completado: no se ha entrenado ningún modelo.")
        return 0

    print("\nResumen del sweep")
    print(f"Intentados: {attempted}/{total}")
    print(f"Completados: {len(completed_sources)}")
    print(f"Fallidos: {len(failures)}")
    for source, return_code in failures:
        print(f"  - {source}: código {return_code}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
