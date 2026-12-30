"""Evaluate the autonomous LangGraph pipeline, with two to five agents."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.run_outputs import (  # noqa: E402
    check_output_dir,
    describe_packages,
    run_evaluation,
)
from scripts.agents.run_single_agent import (  # noqa: E402
    DEFAULT_FEW_SHOT_EXAMPLES,
    HuggingFaceGenerator,
    add_comparison_arguments,
    add_pilot_argument,
    build_retriever,
    build_system_prompt,
    check_no_prompt_overlap,
    check_web_cache,
    choose_thinking_mode,
    describe_code_version,
    describe_generation,
    describe_model,
    load_splits,
    read_question_ids,
    select_evaluation_data,
)
from scripts.experiments.infer_and_evaluate import load_model  # noqa: E402
from src.agents.multi_agent import MultiAgentPipeline  # noqa: E402
from src.agents.multi_agent.pipeline import SYNTHESIZER_PROMPT  # noqa: E402

NUMBER_NAMES = {2: "two", 3: "three", 4: "four", 5: "five"}
SHORT_SYNTHESIZER_PROMPT = ROOT / "prompts" / "synthesizer_short_few_shot.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa la arquitectura autónoma, de dos a cinco agentes."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Adaptador LoRA/QLoRA opcional.")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions_train.json")
    parser.add_argument("--contexts", type=Path, default=ROOT / "data" / "contexts.json")
    parser.add_argument("--context-index", type=Path, default=ROOT / "models" / "context_embeddings.pt")
    parser.add_argument("--retriever", default="fallback_v3")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--device", default="auto")
    add_pilot_argument(parser)
    add_comparison_arguments(parser)
    parser.add_argument(
        "--skip-train-examples",
        type=int,
        default=0,
        metavar="N",
        help="Salta las preguntas que elegiría --pilot-train-examples N.",
    )
    parser.add_argument(
        "--cache-web-failures",
        action="store_true",
        help="Guarda y reproduce también las búsquedas vacías o con error "
        "(requiere --web-cache).",
    )
    parser.add_argument(
        "--short-synthesizer",
        action="store_true",
        help="El Synthesizer pide la respuesta más corta y lleva los ejemplos "
        "few-shot del agente único.",
    )
    parser.add_argument(
        "--extractor-passages",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Pasajes por consulta que recibe el Extractor (más de 1 requiere "
        "fallback_v3).",
    )
    parser.add_argument(
        "--accept-repeated-draft",
        action="store_true",
        help="Acepta el borrador si el Synthesizer lo repite después de que el "
        "Validator lo rechace.",
    )
    parser.add_argument(
        "--skip-step-definer",
        action="store_true",
        help="No llama al modelo en el Step Definer si el plan tiene un solo paso.",
    )
    parser.add_argument(
        "--skip-planner",
        action="store_true",
        help="Quita el Planner y también el Step Definer: se busca directamente "
        "la pregunta original, con el plan por defecto de un solo paso.",
    )
    parser.add_argument(
        "--skip-validator",
        action="store_true",
        help="Quita el Validator y su reintento: el primer borrador del "
        "Synthesizer es la respuesta (incompatible con --accept-repeated-draft).",
    )
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-extractor-queries", type=int, default=2)
    parser.add_argument("--max-validation-retries", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "agents" / "multi_agent")
    return parser.parse_args()


def build_short_synthesizer_prompt(train_data: list[dict[str, Any]], seed: int) -> str:
    """Rellena el prompt corto con los mismos ejemplos que el agente único.

    El Synthesizer recibe la evidencia como JSON, así que el contexto de cada
    ejemplo también es JSON, pero solo con ``id`` y ``context``: la evidencia
    real lleva más campos. La elección de ejemplos no depende de su formato.
    """
    formatted = [
        {**item, "context": json.dumps(
            {"evidence": [{"id": "C1", "context": item["context"]}]},
            ensure_ascii=False,
        )} if item.get("context") else item
        for item in train_data
    ]
    return build_system_prompt(
        SHORT_SYNTHESIZER_PROMPT, "few-shot", formatted,
        DEFAULT_FEW_SHOT_EXAMPLES, seed,
    )


def active_roles(args: argparse.Namespace) -> list[str]:
    """Devuelve los agentes que quedan tras --skip-planner y --skip-validator."""
    removed = set()
    if args.skip_planner:
        removed |= {"planner", "step_definer"}
    if args.skip_validator:
        removed.add("validator")
    roles = ["planner", "step_definer", "extractor", "synthesizer", "validator"]
    return [role for role in roles if role not in removed]


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if min(args.max_steps, args.max_extractor_queries) < 1:
        raise ValueError("Los límites de pasos y consultas deben ser positivos.")
    if args.max_validation_retries < 0:
        raise ValueError("--max-validation-retries no puede ser negativo.")
    if args.extractor_passages > 1 and args.retriever != "fallback_v3":
        raise ValueError("--extractor-passages mayor que 1 necesita fallback_v3.")
    if args.skip_validator and args.accept_repeated_draft:
        raise ValueError(
            "--accept-repeated-draft necesita el Validator: no se puede usar con "
            "--skip-validator."
        )
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Los límites de tokens deben ser positivos.")
    if not args.context_index.is_file():
        raise FileNotFoundError(f"No existe el índice: {args.context_index}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero CUDA no está disponible.")

    train_data, test_data = load_splits(
        args.questions, args.contexts, args.test_size, args.seed
    )
    question_ids = read_question_ids(args.train_question_ids)
    evaluated_split, evaluation_data = select_evaluation_data(
        train_data, test_data, args.pilot_train_examples, args.seed,
        args.skip_train_examples, question_ids,
    )
    synthesizer_prompt = (
        build_short_synthesizer_prompt(train_data, args.seed)
        if args.short_synthesizer else SYNTHESIZER_PROMPT
    )
    check_no_prompt_overlap(evaluation_data, synthesizer_prompt)
    check_web_cache(evaluated_split, args.web_cache)
    if args.cache_web_failures and args.web_cache is None:
        raise ValueError("--cache-web-failures necesita --web-cache.")
    check_output_dir(args.output_dir)
    code_version = describe_code_version()
    retriever = build_retriever(
        args.retriever, args.context_index, device, args.web_cache,
        args.cache_web_failures,
    )
    model, tokenizer = load_model(
        args.model, args.adapter, device, args.load_in_4bit
    )
    llm = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens,
        choose_thinking_mode(args.adapter),
    )
    pipeline = MultiAgentPipeline(
        llm,
        retriever,
        max_steps=args.max_steps,
        max_extractor_queries=args.max_extractor_queries,
        max_validation_retries=args.max_validation_retries,
        synthesizer_prompt=synthesizer_prompt,
        extractor_passages=args.extractor_passages,
        accept_repeated_draft=args.accept_repeated_draft,
        skip_step_definer=args.skip_step_definer,
        skip_planner=args.skip_planner,
        skip_validator=args.skip_validator,
    )
    roles = active_roles(args)

    config = vars(args).copy()
    config.update({
        "device_resolved": str(device),
        "train_examples": len(train_data),
        "test_examples": len(test_data),
        "evaluated_split": evaluated_split,
        "evaluated_examples": len(evaluation_data),
        "question_ids": question_ids,
        "web_cache_used": args.web_cache is not None,
        **describe_model(model, args.model, args.load_in_4bit),
        **describe_generation(llm),
        **code_version,
        "package_versions": describe_packages(),
        "architecture": f"{NUMBER_NAMES[len(roles)]}_autonomous_agents_langgraph",
        # Cada agente lleva su prompt en el código, salvo el Synthesizer corto.
        "resolved_prompt": "src/agents/multi_agent/pipeline.py",
        "synthesizer_prompt": synthesizer_prompt,
        "roles": roles,
    })

    def answer_question(question: str) -> dict[str, Any]:
        result = pipeline.run(question)
        repeated = (
            {"accepted_repeated_draft": bool(
                result["validation"].get("accepted_by_repetition")
            )}
            if args.accept_repeated_draft else {}
        )
        return {
            "prediction": result["answer"],
            "retriever": args.retriever,
            "evidence": result["evidence"],
            "validation": result["validation"],
            "trace": result["trace"],
            "invalid_json_calls": result["invalid_json_calls"],
            **repeated,
        }

    run_evaluation(
        evaluation_data, answer_question, llm, retriever, args.output_dir, config
    )


if __name__ == "__main__":
    main()
