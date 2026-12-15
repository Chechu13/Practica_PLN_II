"""Audita las decisiones de enrutamiento de respaldo de una comparación guardada.

El análisis es diagnóstico, no un evaluador automático de veracidad: si un
contexto local difiere del contexto de referencia anotado, se marca para
revisión, pero no se declara incorrecto. Una búsqueda web exitosa tampoco
demuestra que el fragmento obtenido contenga la respuesta.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = ROOT / "results" / "retrieval_fallback_comparison" / "predictions.json"
DEFAULT_QUESTIONS = ROOT / "data" / "questions_train.json"
DEFAULT_CONTEXTS = ROOT / "data" / "contexts.json"
DEFAULT_OUTPUT = ROOT / "reports" / "error_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audita errores y decisiones de los fallback retrievers v1/v2."
    )
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--contexts", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--versions", nargs="+", choices=("v1", "v2"), default=("v1", "v2"),
        help="Versiones que se incluyen en el análisis.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_context_lookup(path: Path) -> dict[str, dict[str, Any]]:
    raw = load_json(path)
    if isinstance(raw, dict):
        raw = raw.get("contexts", raw.get("data", []))
    if not isinstance(raw, list):
        raise ValueError("contexts.json debe contener una lista de contextos.")
    return {
        str(item["id"]): item
        for item in raw
        if isinstance(item, dict) and item.get("id") is not None
    }


def load_question_lookup(path: Path) -> dict[int, dict[str, Any]]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise ValueError("questions debe contener una lista de preguntas.")
    return {index: item for index, item in enumerate(raw) if isinstance(item, dict)}


def text_for_context(context_id: Any, contexts: dict[str, dict[str, Any]]) -> str:
    if context_id is None:
        return ""
    return str(contexts.get(str(context_id), {}).get("text", ""))


def classify(row: dict[str, Any], version: str) -> str:
    source = row.get(f"{version}_fallback_source", "none")
    gold_id = row.get("gold_context_id")
    accepted_id = row.get(f"{version}_fallback_context_id")
    has_answer = bool(row.get("has_answer"))

    if not has_answer:
        if source == "none":
            return "correct_abstention"
        return "web_false_accept" if source == "web" else "local_false_accept"

    if gold_id:
        if source == "local":
            return (
                "correct_local"
                if str(accepted_id) == str(gold_id)
                else "wrong_local_context"
            )
        if source == "web":
            return "local_to_web"
        return "unnecessary_abstention"

    if source == "web":
        return "web_only_accepted_unverified"
    if source == "local":
        return "local_accept_without_gold"
    return "unnecessary_abstention"


def ranked_contexts(
    row: dict[str, Any], version: str, top_k: int
) -> list[dict[str, Any]]:
    ids = row.get(f"{version}_retrieved_ids") or []
    scores = row.get(f"{version}_retrieved_scores") or []
    cross_scores = row.get(f"{version}_retrieved_cross_encoder_scores") or []
    return [
        {
            "rank": rank + 1,
            "context_id": context_id,
            "bi_encoder_score": scores[rank] if rank < len(scores) else None,
            "cross_encoder_score": (
                cross_scores[rank] if rank < len(cross_scores) else None
            ),
        }
        for rank, context_id in enumerate(ids[:top_k])
    ]


def build_audit_rows(
    predictions: list[dict[str, Any]],
    questions: dict[int, dict[str, Any]],
    contexts: dict[str, dict[str, Any]],
    versions: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    audited = []
    for prediction in predictions:
        dataset_index = int(prediction.get("dataset_index", -1))
        question = questions.get(dataset_index, {})
        gold_id = prediction.get("gold_context_id", question.get("context"))
        for version in versions:
            accepted = prediction.get(f"{version}_fallback_context", "") or ""
            audited.append({
                "dataset_index": dataset_index,
                "version": version,
                "question": prediction.get("question", question.get("question", "")),
                "has_answer": bool(prediction.get("has_answer")),
                "expected_answer": question.get("answer") or "",
                "gold_context_id": gold_id or "",
                "gold_context_text": text_for_context(gold_id, contexts),
                "category": classify(prediction, version),
                "fallback_source": prediction.get(f"{version}_fallback_source", "none"),
                "fallback_route": prediction.get(f"{version}_fallback_route", ""),
                "accepted_context_id": (
                    prediction.get(f"{version}_fallback_context_id") or ""
                ),
                "fallback_score": prediction.get(f"{version}_fallback_score"),
                "accepted_context": accepted,
                "top_contexts": ranked_contexts(prediction, version, top_k),
            })
    return audited


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "dataset_index", "version", "question", "has_answer", "expected_answer",
        "gold_context_id", "gold_context_text", "category", "fallback_source",
        "fallback_route", "accepted_context_id", "fallback_score",
        "accepted_context", "top_contexts",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            serializable = dict(row)
            serializable["top_contexts"] = json.dumps(
                row["top_contexts"], ensure_ascii=False
            )
            writer.writerow({key: serializable.get(key, "") for key in fields})


def write_markdown(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = {}
    for row in rows:
        counts.setdefault(row["version"], Counter())[row["category"]] += 1

    lines = [
        "# Fallback error analysis",
        "",
        "> Diagnóstico heurístico. `wrong_local_context` indica que el ID aceptado",
        "> no coincide con el gold anotado; no demuestra que el contexto sea inútil.",
        "> Las rutas web tampoco se consideran correctas sin revisar la evidencia.",
        "",
        "## Resumen por versión",
        "",
        "| Versión | Categoría | Casos |",
        "|---|---|---:|",
    ]
    summary = {}
    for version, counter in sorted(counts.items()):
        summary[version] = dict(counter)
        for category, count in sorted(counter.items()):
            lines.append(f"| {version} | `{category}` | {count} |")

    review_categories = {
        "wrong_local_context", "local_to_web", "unnecessary_abstention",
        "web_false_accept", "local_false_accept", "local_accept_without_gold",
    }
    review_rows = [row for row in rows if row["category"] in review_categories]
    lines.extend(["", "## Casos que requieren revisión", ""])
    if not review_rows:
        lines.append("No se han encontrado casos en las categorías seleccionadas.")

    for row in review_rows:
        lines.extend([
            f"### [{row['version']}] #{row['dataset_index']} — {row['category']}",
            "",
            f"**Pregunta:** {row['question']}",
            "",
            f"**Respuesta esperada:** {row['expected_answer'] or '(sin respuesta anotada)'}",
            "",
            f"**Gold:** `{row['gold_context_id'] or 'none'}`",
            "",
            f"**Decisión:** {row['fallback_source']} / {row['fallback_route']} "
            f"(score: {row['fallback_score']})",
            "",
        ])
        if row["accepted_context"]:
            lines.extend(["**Evidencia aceptada:**", "", row["accepted_context"], ""])
        if row["gold_context_text"]:
            lines.extend(["**Contexto gold:**", "", row["gold_context_text"], ""])
        lines.extend(["**Top contextos locales:**", ""])
        if row["top_contexts"]:
            lines.extend([
                "| Rank | Context ID | Bi-Encoder | Cross-Encoder |",
                "|---:|---|---:|---:|",
            ])
            for item in row["top_contexts"]:
                lines.append(
                    f"| {item['rank']} | `{item['context_id']}` | "
                    f"{item['bi_encoder_score']} | {item['cross_encoder_score']} |"
                )
        else:
            lines.append("No hay resultados locales guardados.")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k debe ser al menos 1.")

    predictions = load_json(args.predictions)
    if isinstance(predictions, dict):
        predictions = predictions.get("predictions", predictions.get("results", []))
    if not isinstance(predictions, list):
        raise ValueError("predictions.json debe contener una lista de predicciones.")

    contexts = load_context_lookup(args.contexts)
    questions = load_question_lookup(args.questions)
    rows = build_audit_rows(
        predictions, questions, contexts, args.versions, args.top_k
    )

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "error_analysis.csv"
    markdown_path = args.output / "error_analysis.md"
    summary_path = args.output / "summary.json"

    write_csv(rows, csv_path)
    summary = write_markdown(rows, markdown_path)
    summary_payload = {
        "predictions_file": str(args.predictions),
        "questions_file": str(args.questions),
        "contexts_file": str(args.contexts),
        "top_k": args.top_k,
        "versions": list(args.versions),
        "total_prediction_version_rows": len(rows),
        "categories": summary,
        "interpretation_note": (
            "La diferencia respecto al gold se marca para revisión; no equivale "
            "automáticamente a evidencia incorrecta. Los resultados web no se "
            "verifican factual ni semánticamente por este script."
        ),
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Auditoría completada: {len(predictions)} predicciones.")
    for version, categories in summary.items():
        print(f"\n{version}:")
        for category, count in sorted(categories.items()):
            print(f"  {category}: {count}")
    print(f"\nCSV: {csv_path}")
    print(f"Markdown: {markdown_path}")
    print(f"Resumen: {summary_path}")


if __name__ == "__main__":
    main()
