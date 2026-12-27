"""Aplica el criterio de T-006 a las pasadas guardadas, sin modelo, web ni GPU.

La primera carpeta de ``--multi`` es la referencia (Qwen2.5-7B). Ejemplo:
    python scripts/agents/compare_base_models.py \
        --multi results/agents/multi_qwen25 results/agents/multi_qwen35 \
        --single results/agents/single_qwen25 results/agents/single_qwen35
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.replay_flow_options import (  # noqa: E402
    compare,
    print_configuration,
    split_by_answer,
)
from scripts.agents.run_single_agent import read_question_ids  # noqa: E402
from src.evaluate import exact_match_score  # noqa: E402

QUESTION_IDS = ROOT / "configs" / "train_question_ids_t004.txt"
# Son dos comparaciones principales, una por modelo nuevo: 5 % / 2 = 2,5 %.
PRIMARY_LEVEL = 97.5
SECONDARY_LEVEL = 95
MAX_EXTRA_FALSE_ACCEPTS = 1
# No está vacía y no coincide con ninguna referencia: falla en EM y, si la
# pregunta no es respondible, cuenta como falso aceptado.
ERROR_PREDICTION = "__pregunta_con_error__"
# Lo que debe coincidir para que solo cambie el modelo o la arquitectura.
SHARED_SETTINGS = (
    "load_in_4bit", "max_length", "max_new_tokens", "retriever", "seed", "web_cache",
    "git_commit",
)
FLOW_SETTINGS = ("short_synthesizer", "extractor_passages", "accept_repeated_draft",
                 "skip_step_definer")


def load_run(run_dir: Path, question_ids: list[str]) -> dict[str, Any]:
    """Lee una pasada completa y ordena sus preguntas como la lista.

    Raises:
        ValueError: Si la pasada no terminó o no tiene justo esas preguntas.
    """
    config = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    if config["run_status"] != "completed":
        raise ValueError(f"{run_dir} no es una pasada completa: {config['run_status']}.")
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    if sorted(row["question_id"] for row in rows) != sorted(question_ids):
        raise ValueError(f"{run_dir} no tiene justo las {len(question_ids)} preguntas.")
    by_id = {
        row["question_id"]: (
            {**row, "prediction": ERROR_PREDICTION} if row["error"] else row
        )
        for row in rows
    }
    return {
        "name": run_dir.name,
        "model": config["model"],
        "config": config,
        "rows": [by_id[question_id] for question_id in question_ids],
    }


def failed_searches(row: dict[str, Any]) -> int:
    """Cuenta las búsquedas web sin resultados, también las que da la caché.

    ``web_failed_searches`` no sirve aquí: solo cuenta las hechas en vivo.
    """
    return sum(
        search["n_results"] == 0
        for retrieval in row["retrievals"] for search in retrieval["web_searches"]
    )


def false_accepts(rows: list[dict[str, Any]]) -> int:
    """Cuenta las preguntas no respondibles que se contestan."""
    return sum(bool(r["prediction"].strip()) for r in rows if not r["has_answer"])


def evaluate_pair(
    old: list[dict[str, Any]], new: list[dict[str, Any]], level: float
) -> dict[str, Any]:
    """Compara dos pasadas: aciertos en respondibles y falsos aceptados."""
    groups = [split_by_answer(rows)["respondibles"] for rows in (old, new)]
    return {
        **compare(*groups, level),
        "n_answerable": len(groups[0]),
        "n_unanswerable": len(old) - len(groups[0]),
        "extra_false_accepts": false_accepts(new) - false_accepts(old),
    }


def meets_criterion(result: dict[str, Any]) -> bool:
    """Criterio de T-006, fijado antes de medir."""
    return (
        result["em"]["low"] > 0
        and result["extra_false_accepts"] <= MAX_EXTRA_FALSE_ACCEPTS
    )


def without_web_failures(
    old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Quita las preguntas con algún fallo web en cualquiera de las dos pasadas."""
    kept = [
        (a, b) for a, b in zip(old, new)
        if not failed_searches(a) and not failed_searches(b)
    ]
    return [a for a, _ in kept], [b for _, b in kept]


def choose_model(
    reference: dict[str, Any], candidates: list[dict[str, Any]]
) -> list[str]:
    """Devuelve el modelo que se adopta; varios si empatan en EM."""
    passing = {
        run["model"]: sum(
            exact_match_score(row["prediction"], row["reference"])
            for row in run["rows"] if row["has_answer"]
        )
        for run in candidates
        if meets_criterion(evaluate_pair(reference["rows"], run["rows"], PRIMARY_LEVEL))
    }
    if not passing:
        return [reference["model"]]
    return [name for name, hits in passing.items() if hits == max(passing.values())]


def print_run(run: dict[str, Any]) -> None:
    """Escribe aciertos, coste, fallos web y errores de una pasada."""
    rows = run["rows"]
    print_configuration(f"{run['name']} ({run['model']})", rows)
    failed = [row for row in rows if failed_searches(row)]
    print(
        f"  búsquedas web {sum(row['web_searches'] for row in rows)}, "
        f"fallidas {sum(failed_searches(row) for row in failed)} "
        f"en {len(failed)} preguntas (en vivo o de la caché)"
    )
    errors = [row["question_id"] for row in rows if row["error"]]
    if errors:
        print(
            f"  *** AVISO: {len(errors)} preguntas con error: {errors}. Cuentan como "
            "fallo de EM y, si no son respondibles, como falso aceptado ***"
        )


def warn_different_settings(
    old: dict[str, Any], new: dict[str, Any], settings: tuple[str, ...]
) -> None:
    """Avisa si las dos pasadas se diferencian en algo que debía ser igual."""
    different = [
        name for name in settings if old["config"].get(name) != new["config"].get(name)
    ]
    if different:
        print(f"  *** AVISO: ajustes distintos: {', '.join(different)} ***")


def print_result(result: dict[str, Any], level: float) -> None:
    """Escribe la diferencia, su intervalo y los falsos aceptados."""
    em = result["em"]
    print(
        f"  EM en {result['n_answerable']} respondibles: {em['difference']:+.2f} puntos, "
        f"intervalo del {level} % de {em['low']:.4f} a {em['high']:.4f}\n"
        f"  ganan {len(result['wins'])}: {result['wins']}\n"
        f"  pierden {len(result['losses'])}: {result['losses']}\n"
        f"  falsos aceptados en {result['n_unanswerable']} no respondibles: "
        f"{result['extra_false_accepts']:+d}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--multi", type=Path, nargs="+", required=True, metavar="CARPETA",
        help="Pasadas del multiagente; la primera es la referencia.",
    )
    parser.add_argument(
        "--single", type=Path, nargs="*", default=[], metavar="CARPETA",
        help="Pasadas del agente único, para la comparación secundaria.",
    )
    args = parser.parse_args()

    question_ids = read_question_ids(QUESTION_IDS)
    multi = [load_run(path, question_ids) for path in args.multi]
    single = [load_run(path, question_ids) for path in args.single]
    reference, candidates = multi[0], multi[1:]
    for run in multi + single:
        print_run(run)

    for run in candidates:
        print(f"\nPRINCIPAL: multiagente, [{run['name']}] menos [{reference['name']}]")
        warn_different_settings(reference, run, SHARED_SETTINGS + FLOW_SETTINGS)
        result = evaluate_pair(reference["rows"], run["rows"], PRIMARY_LEVEL)
        print_result(result, PRIMARY_LEVEL)
        print(f"  {'CUMPLE' if meets_criterion(result) else 'NO CUMPLE'} el criterio")

        old, new = without_web_failures(reference["rows"], run["rows"])
        print("  Análisis secundario, sin las preguntas con fallo web en alguna:")
        if any(row["has_answer"] for row in old):
            print_result(evaluate_pair(old, new, PRIMARY_LEVEL), PRIMARY_LEVEL)
        else:
            print("  no quedan preguntas respondibles")
    if candidates:
        chosen = choose_model(reference, candidates)
        print(f"\nMODELO SEGÚN EL CRITERIO: {' o '.join(chosen)}")

    for alone in single:
        for run in multi:
            if run["model"] == alone["model"]:
                print(f"\nSECUNDARIA: [{run['name']}] menos [{alone['name']}]")
                warn_different_settings(alone, run, SHARED_SETTINGS)
                result = evaluate_pair(alone["rows"], run["rows"], SECONDARY_LEVEL)
                print_result(result, SECONDARY_LEVEL)


if __name__ == "__main__":
    main()
