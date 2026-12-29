"""Compara, por pares, variantes del multiagente con el mismo modelo (T-005).

Solo usa pasadas guardadas: ni modelo, ni web, ni GPU. Con ``--without-validator``
calcula además cada pasada sin Validator, a partir de sus respuestas guardadas.

Ejemplo:
    python scripts/agents/compare_flow_variants.py \
        --reference results/agents/cinco_agentes \
        --variant results/agents/tres_agentes --without-validator
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.compare_base_models import (  # noqa: E402
    QUESTION_IDS,
    SHARED_SETTINGS,
    false_accepts,
    load_run,
    print_run,
    warn_different_settings,
)
from scripts.agents.replay_flow_options import (  # noqa: E402
    compare,
    print_configuration,
    replay_without_validator,
    split_by_answer,
)
from scripts.agents.run_single_agent import read_question_ids  # noqa: E402
from src.evaluate import exact_match_score  # noqa: E402

# Entre variantes solo deben cambiar los agentes que se quitan.
FIXED_SETTINGS = (
    "model", "model_revision", *SHARED_SETTINGS, "cache_web_failures",
    "synthesizer_prompt", "extractor_passages", "accept_repeated_draft",
    "max_extractor_queries", "max_validation_retries",
)
# Criterio de T-005, aprobado el 2026-12-29 antes de medir.
CANDIDATE_SIZES = (3, 2)
MAX_EXTRA_FALSE_ACCEPTS = 1


def count_agents(config: dict[str, Any], without_validator: bool = False) -> int:
    """Cuenta los agentes de una pasada; --skip-planner quita dos."""
    skips_validator = without_validator or bool(config.get("skip_validator"))
    return 5 - 2 * bool(config.get("skip_planner")) - skips_validator


def make_version(
    name: str, config: dict[str, Any], rows: list[dict[str, Any]], replay: bool = False
) -> dict[str, Any]:
    """Reúne lo que necesita el criterio de una versión.

    Los errores de una pasada real cuentan en contra. En un replay no: queda
    pendiente ejecutar esas preguntas sin Validator.
    """
    return {
        "name": name,
        "config": config,
        "rows": rows,
        "replay": replay,
        "agents": count_agents(config, without_validator=replay),
        "hits": sum(exact_match_score(r["prediction"], r["reference"]) for r in rows),
        "false_accepts": false_accepts(rows),
        "pending": [r["question_id"] for r in rows if replay and r.get("error")],
    }


def meets_criterion(reference: dict[str, Any], version: dict[str, Any]) -> bool:
    """Al menos los mismos aciertos y como máximo un falso aceptado más."""
    return (
        version["hits"] >= reference["hits"]
        and version["false_accepts"]
        <= reference["false_accepts"] + MAX_EXTRA_FALSE_ACCEPTS
    )


def select_candidates(versions: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Devuelve la versión de tres y la de dos agentes, si están.

    Una pasada real tiene preferencia sobre el replay del mismo tamaño.

    Raises:
        ValueError: Si hay dos pasadas reales del mismo tamaño.
    """
    candidates: dict[int, dict[str, Any]] = {}
    for version in sorted(versions, key=lambda item: item["replay"]):
        size = version["agents"]
        if size not in CANDIDATE_SIZES:
            continue
        if size not in candidates:
            candidates[size] = version
        elif not version["replay"]:
            raise ValueError(f"Hay dos pasadas de {size} agentes: compara solo una.")
    return candidates


def choose_version(
    reference: dict[str, Any], candidates: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    """Aplica el criterio; ``None`` si falta una versión o tiene pendientes."""
    if set(candidates) != set(CANDIDATE_SIZES):
        return None
    if any(version["pending"] for version in candidates.values()):
        return None
    passing = [v for v in candidates.values() if meets_criterion(reference, v)]
    # Más aciertos y, si empatan, menos agentes.
    return max(passing, key=lambda v: (v["hits"], -v["agents"]), default=reference)


def print_decision(reference: dict[str, Any], others: list[dict[str, Any]]) -> None:
    """Escribe si cumple cada versión y cuál se elige."""
    candidates = select_candidates(others)
    print("\nCRITERIO DE T-005")
    for version in (reference, *others):
        rows = version["rows"]
        if version is reference:
            verdict = "referencia"
        elif version["agents"] not in candidates or (
            candidates[version["agents"]] is not version
        ):
            verdict = "solo informativa, NO es candidata"
        elif version["pending"]:
            verdict = "SIN DECIDIR"
        else:
            verdict = "cumple" if meets_criterion(reference, version) else "no cumple"
        n_unanswerable = sum(not row["has_answer"] for row in rows)
        print(
            f"  {version['name']} ({version['agents']} agentes): "
            f"aciertos {version['hits']}/{len(rows)}, "
            f"falsos aceptados {version['false_accepts']}/{n_unanswerable}, {verdict}"
        )
    chosen = choose_version(reference, candidates)
    if chosen:
        print(f"VERSIÓN ELEGIDA: {chosen['name']} ({chosen['agents']} agentes)")
        return
    missing = [str(size) for size in CANDIDATE_SIZES if size not in candidates]
    reason = (
        f"falta la versión de {' y '.join(missing)} agentes" if missing
        else "hay preguntas pendientes de ejecutar sin Validator"
    )
    print(f"VERSIÓN ELEGIDA: SIN DECIDIR, {reason}")


def compare_variant(
    old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compara dos configuraciones: aciertos, falsos aceptados y coste."""
    return {
        "respondibles": compare(
            split_by_answer(old)["respondibles"], split_by_answer(new)["respondibles"]
        ),
        "todas": compare(old, new),
        "false_accepts": (false_accepts(old), false_accepts(new)),
        "cost": {
            field: tuple(sum(row[field] for row in rows) for rows in (old, new))
            for field in ("llm_calls", "input_tokens", "output_tokens")
        },
    }


def print_variant(result: dict[str, Any]) -> None:
    """Escribe las diferencias en puntos, con su IC del 95 %, y el coste."""
    for group in ("respondibles", "todas"):
        values = result[group]
        print(f"  {group}:")
        for metric in ("em", "f1"):
            item = values[metric]
            print(
                f"    {metric.upper()} {item['difference']:+.2f} puntos, "
                f"IC 95 % de {item['low']:.2f} a {item['high']:.2f}"
            )
        print(
            f"    gana {len(values['wins'])}: {values['wins']}\n"
            f"    pierde {len(values['losses'])}: {values['losses']}"
        )
    old, new = result["false_accepts"]
    print(f"  falsos aceptados: de {old} a {new} ({new - old:+d})")
    for field, (before, after) in result["cost"].items():
        percent = 100 * (after - before) / before
        print(f"  {field}: de {before} a {after} ({percent:+.1f} %)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True, metavar="CARPETA")
    parser.add_argument(
        "--variant", type=Path, nargs="*", default=[], metavar="CARPETA"
    )
    parser.add_argument(
        "--question-ids", type=Path, default=QUESTION_IDS, metavar="ARCHIVO",
        help="Preguntas que debe tener cada pasada (por defecto, las 140 de T-004).",
    )
    parser.add_argument(
        "--without-validator", action="store_true",
        help="Añade cada pasada sin Validator, calculada con sus respuestas.",
    )
    args = parser.parse_args()

    question_ids = read_question_ids(args.question_ids)
    runs = [load_run(path, question_ids) for path in (args.reference, *args.variant)]
    versions = []
    for run in runs:
        print_run(run)
        versions.append(make_version(run["name"], run["config"], run["rows"]))
        # Una pasada que ya no tenía Validator no necesita replay.
        if args.without_validator and not run["config"].get("skip_validator"):
            name = f"{run['name']}, sin Validator (replay)"
            rows = replay_without_validator(run["rows"], run["config"])
            print_configuration(name, rows)
            version = make_version(name, run["config"], rows, replay=True)
            versions.append(version)
            if version["pending"]:
                print(
                    f"  *** AVISO: {len(version['pending'])} preguntas con error: "
                    f"{version['pending']}. La versión sin Validator no se puede "
                    "decidir hasta ejecutarlas de verdad con --skip-validator; las "
                    "cifras de esta versión son provisionales ***"
                )

    reference, *others = versions
    for version in others:
        print(f"\n[{version['name']}] menos [{reference['name']}]")
        warn_different_settings(reference, version, FIXED_SETTINGS)
        print_variant(compare_variant(reference["rows"], version["rows"]))
    print_decision(reference, others)


if __name__ == "__main__":
    main()
