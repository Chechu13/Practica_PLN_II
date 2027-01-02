"""Recalcula las métricas de Gemma 4 E4B con las respuestas guardadas.

La extracción de ``notebooks/gemma4_comparison.ipynb`` dejó marcas de fin de
turno pegadas a la respuesta (``12%<turn|>``), y el EM las contaba como fallo.
Aquí se quitan y se vuelve a evaluar, sin modelo ni GPU. Los archivos originales
no se modifican: la corrección se escribe en ``corrected/``.

Uso:
    python scripts/experiments/recalculate_gemma4_e4b.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate_predictions, exact_match_score  # noqa: E402

RESULTS_DIR = ROOT / "results" / "gemma4_comparison" / "gemma4_e4b"
END_OF_TURN = "<turn|>"
EMPTY_MARK = "<empty>"


def clean_prediction(text: str) -> str:
    """Devuelve lo anterior a la primera marca de fin de turno."""
    return text.split(END_OF_TURN, 1)[0].strip()


def correct_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Limpia cada respuesta e indica si se guardó con marca de fin."""
    return [
        {
            "dataset_index": row["dataset_index"],
            "reference": row["reference"],
            "has_answer": row["has_answer"],
            "prediction": clean_prediction(row["prediction"]),
            # Sin la marca, el extractor pudo perder la respuesta y dejar solo texto
            # posterior: no se sabe si lo guardado es la respuesta.
            "has_end_mark": END_OF_TURN in row["prediction"],
        }
        for row in rows
    ]


def count_empty_mark_as_abstention(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cuenta un ``<empty>`` literal como abstención: es una lectura, no un dato."""
    return [
        {**row, "prediction": ""} if row["prediction"] == EMPTY_MARK else row
        for row in rows
    ]


def exact_match_range(rows: list[dict[str, Any]]) -> list[float]:
    """EM si las respuestas sin marca de fin fueran todas fallos o todas aciertos."""
    hits = sum(
        exact_match_score(row["prediction"], row["reference"])
        for row in rows if row["has_end_mark"]
    )
    unmarked = sum(not row["has_end_mark"] for row in rows)
    return [round(100 * n / len(rows), 2) for n in (hits, hits + unmarked)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula las métricas de unas respuestas ya corregidas."""
    unanswerable = [row for row in rows if not row["has_answer"]]
    return {
        "overall": evaluate_predictions(rows),
        "answerable": evaluate_predictions([r for r in rows if r["has_answer"]]),
        "unanswerable": evaluate_predictions(unanswerable),
        "false_answers": sum(bool(row["prediction"]) for row in unanswerable),
        "predictions_without_end_mark": sum(not row["has_end_mark"] for row in rows),
        "exact_match_range": exact_match_range(rows),
        "overall_if_empty_mark_is_abstention": evaluate_predictions(
            count_empty_mark_as_abstention(rows)
        ),
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def recalculate(results_dir: Path) -> dict[str, Any]:
    """Corrige las dos versiones y guarda el resultado en ``corrected/``."""
    output_dir = results_dir / "corrected"
    output_dir.mkdir(exist_ok=True)
    metrics = {}
    for version in ("base", "finetuned"):
        source = results_dir / f"{version}_predictions.json"
        rows = correct_rows(json.loads(source.read_text(encoding="utf-8")))
        write_json(output_dir / f"{version}_predictions.json", rows)
        metrics[version] = summarize(rows)
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    metrics = recalculate(parser.parse_args().results_dir)
    for version, values in metrics.items():
        overall = values["overall"]
        low, high = values["exact_match_range"]
        print(
            f"{version}: EM {overall['exact_match']:.2f}, F1 {overall['f1_score']:.2f}, "
            f"sin marca de fin {values['predictions_without_end_mark']}, "
            f"rango de EM {low:.2f} a {high:.2f}, EM con <empty> como abstención "
            f"{values['overall_if_empty_mark_is_abstention']['exact_match']:.2f}"
        )


if __name__ == "__main__":
    main()
