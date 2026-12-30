"""Mide las opciones B y C con las respuestas guardadas, sin modelo, web ni GPU.

B (aceptar el borrador repetido) y C (saltarse el Step Definer) solo quitan
llamadas: no hacen falta respuestas nuevas del modelo. Se ejecuta el pipeline
real, y el modelo y el buscador se sustituyen por lo que devolvieron en su día.

Ejemplo:
    python scripts/agents/replay_flow_options.py \
        --base results/agents/train140_multi_agent_4bit_base \
        --variant results/agents/train140_multi_agent_4bit_a
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402
from src.evaluate import exact_match_score, f1_score  # noqa: E402

# El mismo bootstrap que en reports/experiments.md.
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42
OPTIONS = {
    "sin opciones": {},
    "B": {"accept_repeated_draft": True},
    "C": {"skip_step_definer": True},
    "B+C": {"accept_repeated_draft": True, "skip_step_definer": True},
}

# Opciones con las que pudo ejecutarse la pasada; las antiguas no las guardan todas.
SAVED_OPTIONS = ("accept_repeated_draft", "skip_step_definer", "skip_planner")


class ReplayMismatch(RuntimeError):
    """El pipeline pide algo que no está guardado o no reproduce la pasada."""


class SavedLLM:
    """Devuelve las respuestas guardadas de una pregunta.

    Los prompts no se guardaron. Por eso la primera ejecución, sin opciones,
    reparte las respuestas por orden y anota a qué prompt corresponde cada una.
    Después se buscan por prompt, y uno que no se vio entonces es un error.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.pending = list(calls)
        self.by_prompt: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.recording = True
        self.used: list[dict[str, Any]] = []

    def generate(self, question: str, context: str, system_prompt: str) -> str:
        key = (system_prompt, question, context)
        if self.recording:
            if not self.pending:
                raise ReplayMismatch("El pipeline hace más llamadas que las guardadas.")
            call = self.pending.pop(0)
            known = self.by_prompt.setdefault(key, call)
            if known["raw_output"] != call["raw_output"]:
                raise ReplayMismatch("Un mismo prompt tiene dos respuestas distintas.")
        elif key not in self.by_prompt:
            raise ReplayMismatch("La opción necesita una respuesta que no está guardada.")
        call = self.by_prompt[key]
        self.used.append(call)
        return call["raw_output"]


class SavedRetriever:
    """Devuelve las recuperaciones guardadas de una pregunta, por consulta."""

    def __init__(self, retrievals: list[dict[str, Any]]) -> None:
        self.by_query: dict[str, dict[str, Any]] = {}
        for item in retrievals:
            known = self.by_query.setdefault(item["query"], item)
            if known["context"] != item["context"]:
                raise ReplayMismatch("Una misma consulta tiene dos resultados distintos.")

    def retrieve(self, query: str, n_passages: int = 1) -> dict[str, Any]:
        if query not in self.by_query:
            raise ReplayMismatch(f"Consulta sin guardar: {query}")
        return self.by_query[query]


def replay_question(
    row: dict[str, Any], config: dict[str, Any],
    combinations: dict[str, dict[str, bool]] = OPTIONS,
) -> dict[str, dict[str, Any]]:
    """Responde una pregunta guardada con cada combinación de opciones.

    Las opciones se añaden a las que ya tenía la pasada. La primera combinación
    debe estar vacía: es la que comprueba que se reproduce lo guardado.

    Raises:
        ReplayMismatch: Si sin opciones no sale exactamente lo guardado.
    """
    llm = SavedLLM(row["llm_call_details"])
    retriever = SavedRetriever(row["retrievals"])
    saved_options = {name: config.get(name, False) for name in SAVED_OPTIONS}
    replayed = {}
    for name, options in combinations.items():
        pipeline = MultiAgentPipeline(
            llm, retriever,
            max_steps=config["max_steps"],
            max_extractor_queries=config["max_extractor_queries"],
            max_validation_retries=config["max_validation_retries"],
            synthesizer_prompt=config["synthesizer_prompt"],
            extractor_passages=config["extractor_passages"],
            **{**saved_options, **options},
        )
        llm.used = []
        result = pipeline.run(row["question"])
        if llm.recording:
            same = (result["answer"], result["trace"]) == (row["prediction"], row["trace"])
            if llm.pending or not same:
                raise ReplayMismatch(f"{row['question_id']} no se reproduce sin opciones.")
            llm.recording = False
        replayed[name] = {
            "question_id": row["question_id"],
            "reference": row["reference"],
            "has_answer": row["has_answer"],
            "prediction": result["answer"],
            "llm_calls": len(llm.used),
            "input_tokens": sum(call["input_tokens"] for call in llm.used),
            "output_tokens": sum(call["output_tokens"] for call in llm.used),
        }
    return replayed


def replay_without_validator(
    rows: list[dict[str, Any]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Calcula lo que habría respondido una pasada con Validator si no lo tuviera.

    Quitar el Validator solo quita llamadas: el primer borrador ya está guardado.
    Una pregunta con error se devuelve igual, con su error: no se sabe qué habría
    respondido sin Validator, aunque el fallo llegara después del borrador. Quien
    use el resultado debe tratarla como pendiente de ejecutar, no como un fallo.
    """
    if config.get("skip_validator"):
        raise ValueError("La pasada ya se ejecutó sin Validator.")
    combinations = {"guardada": {}, "sin Validator": {"skip_validator": True}}
    return [
        row if row.get("error")
        else replay_question(row, config, combinations)["sin Validator"]
        for row in rows
    ]


def replay_run(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Reproduce una pasada guardada con todas las combinaciones de opciones."""
    config = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    if any(config.get(name) for name in (*SAVED_OPTIONS, "skip_validator")):
        raise ValueError(f"{run_dir} ya se ejecutó con alguna de las opciones.")
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    replayed = [replay_question(json.loads(line), config) for line in lines]
    return {name: [question[name] for question in replayed] for name in OPTIONS}


def bootstrap_interval(
    differences: list[float], level: float = 95
) -> tuple[float, float]:
    """Intervalo de la media por bootstrap pareado, con la semilla reiniciada."""
    rng = random.Random(BOOTSTRAP_SEED)
    size = len(differences)
    means = sorted(
        sum(rng.choices(differences, k=size)) / size for _ in range(BOOTSTRAP_SAMPLES)
    )
    tail = round(BOOTSTRAP_SAMPLES * (100 - level) / 200)
    return means[tail], means[-tail - 1]


def mcnemar_exact(wins: int, losses: int) -> float:
    """Valor p bilateral de McNemar exacto, con las preguntas que cambian."""
    total = wins + losses
    tail = sum(comb(total, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**total)


def compare(
    old: list[dict[str, Any]], new: list[dict[str, Any]], level: float = 95
) -> dict[str, Any]:
    """Compara dos configuraciones pregunta a pregunta; diferencias en puntos."""
    if [row["question_id"] for row in old] != [row["question_id"] for row in new]:
        raise ValueError("Las dos configuraciones no tienen las mismas preguntas.")
    summary: dict[str, Any] = {}
    for name, score in (("em", exact_match_score), ("f1", f1_score)):
        gains = [
            score(b["prediction"], b["reference"]) - score(a["prediction"], a["reference"])
            for a, b in zip(old, new)
        ]
        low, high = bootstrap_interval(gains, level)
        summary[name] = {
            "difference": 100 * sum(gains) / len(gains), "low": 100 * low, "high": 100 * high
        }
        if name == "em":
            summary["wins"] = [b["question_id"] for b, gain in zip(new, gains) if gain > 0]
            summary["losses"] = [b["question_id"] for b, gain in zip(new, gains) if gain < 0]
    summary["mcnemar_p"] = mcnemar_exact(len(summary["wins"]), len(summary["losses"]))
    summary["changed_answers"] = [
        b["question_id"] for a, b in zip(old, new) if a["prediction"] != b["prediction"]
    ]
    return summary


def split_by_answer(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Separa las preguntas respondibles de las que no lo son."""
    return {
        "respondibles": [row for row in rows if row["has_answer"]],
        "no respondibles": [row for row in rows if not row["has_answer"]],
    }


def print_configuration(name: str, rows: list[dict[str, Any]]) -> None:
    """Escribe los aciertos, las abstenciones y el coste de una configuración."""
    print(f"\n{name}")
    for group, items in split_by_answer(rows).items():
        n = len(items)
        hits = sum(exact_match_score(r["prediction"], r["reference"]) for r in items)
        f1 = sum(f1_score(r["prediction"], r["reference"]) for r in items)
        answered = sum(bool(r["prediction"].strip()) for r in items)
        print(
            f"  {group}: EM {hits}/{n} ({100 * hits / n:.2f}), F1 {100 * f1 / n:.2f}, "
            f"contestadas {answered}, abstenciones {n - answered}"
        )
    totals = [
        sum(r[field] for r in rows)
        for field in ("llm_calls", "input_tokens", "output_tokens")
    ]
    print("  llamadas {}, tokens de entrada {}, de salida {}".format(*totals))


def print_comparison(
    name: str, old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> None:
    """Escribe la diferencia pareada en cada grupo de preguntas."""
    print(f"\n{name}")
    old_groups = split_by_answer(old)
    for group, items in split_by_answer(new).items():
        result = compare(old_groups[group], items)
        print(f"  {group}:")
        for metric in ("em", "f1"):
            values = result[metric]
            print(
                f"    {metric.upper()} {values['difference']:+.4f}, "
                f"IC 95 % de {values['low']:.4f} a {values['high']:.4f}"
            )
        print(
            f"    ganan {result['wins']}\n    pierden {result['losses']}\n"
            f"    McNemar exacto p = {result['mcnemar_p']:.4f}\n"
            f"    otra respuesta {result['changed_answers']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="Pasada de referencia.")
    parser.add_argument("--variant", type=Path, required=True, help="Pasada con A.")
    args = parser.parse_args()

    base, variant = replay_run(args.base), replay_run(args.variant)
    print("Sin opciones se reproducen exactamente las respuestas y trazas guardadas.")
    configurations = {
        **{f"base, {name}": rows for name, rows in base.items()},
        **{f"A, {name}": rows for name, rows in variant.items()},
    }
    for name, rows in configurations.items():
        print_configuration(name, rows)
    for name, rows in configurations.items():
        if name != "base, sin opciones":
            print_comparison(f"[{name}] menos [base]", base["sin opciones"], rows)
    for name in ("B", "C", "B+C"):
        print_comparison(
            f"[A, {name}] menos [A]", variant["sin opciones"], variant[name]
        )


if __name__ == "__main__":
    main()
