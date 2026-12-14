"""Evaluate the single-agent RAG workflow orchestrated with LangGraph.

This is an architectural comparison with run_single_agent.py: it deliberately
keeps retrieval and generation behavior unchanged so any differences can be
attributed to orchestration/runtime rather than a different QA strategy.
"""
from __future__ import annotations

import json
from typing import Any, TypedDict

import torch
from langgraph.graph import END, START, StateGraph

from scripts.agents.run_single_agent import (
    HuggingFaceGenerator,
    build_system_prompt,
    build_retriever,
    load_splits,
    parse_args,
)
from scripts.experiments.infer_and_evaluate import (
    evaluate_by_answer_status,
    load_model,
)
from src.agents.single_agent import normalize_answer


class AgentState(TypedDict, total=False):
    question: str
    context: str
    context_id: str | None
    retrieval_score: float | None
    retrieval_source: str | None
    answer: str


def build_agent_graph(generator: HuggingFaceGenerator, retriever: Any,
                      system_prompt: str):
    """Build retrieve -> conditional answer/abstain graph."""
    def retrieve_node(state: AgentState) -> dict[str, Any]:
        result = retriever.retrieve(state["question"]) if retriever else {}
        return {
            "context": str(result.get("context") or ""),
            "context_id": result.get("context_id"),
            "retrieval_score": result.get("score"),
            "retrieval_source": result.get("source"),
        }

    def generate_node(state: AgentState) -> dict[str, str]:
        raw = generator.generate(
            state["question"], state.get("context", ""), system_prompt
        )
        return {"answer": normalize_answer(raw)}

    def abstain_node(_: AgentState) -> dict[str, str]:
        return {"answer": ""}

    def route_after_retrieval(state: AgentState) -> str:
        # Match SingleAgent semantics: with retrieval enabled, empty evidence
        # means abstention without an LLM call.
        if retriever is not None and not state.get("context", "").strip():
            return "abstain"
        return "generate"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("abstain", abstain_node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"generate": "generate", "abstain": "abstain"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("abstain", END)
    return graph.compile()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("--max-length y --max-new-tokens deben ser positivos.")
    if args.prompt_mode == "few-shot" and args.few_shot_examples <= 0:
        raise ValueError("--few-shot-examples debe ser mayor que cero.")
    if args.context_mode == "retrieved" and not args.context_index.is_file():
        raise FileNotFoundError(
            f"No existe el índice: {args.context_index}. "
            "Ejecuta antes scripts/create_context_embeddings.py."
        )

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible.")

    train_data, test_data = load_splits(
        args.questions, args.contexts, args.test_size, args.seed
    )
    prompt_path = args.prompt or (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "prompts"
        / ("few_shot.md" if args.prompt_mode == "few-shot" else "primer.md")
    )
    if not prompt_path.is_file():
        raise FileNotFoundError(f"No existe el prompt: {prompt_path}")
    system_prompt = build_system_prompt(
        prompt_path, args.prompt_mode, train_data,
        args.few_shot_examples, args.seed,
    )

    retriever = None
    if args.context_mode == "retrieved":
        retriever = build_retriever(args.retriever, args.context_index, device)

    model, tokenizer = load_model(args.model, args.adapter, device)
    generator = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens
    )
    app = build_agent_graph(generator, retriever, system_prompt)

    rows = []
    for index, sample in enumerate(test_data, start=1):
        state = app.invoke({"question": sample["question"]})
        rows.append({
            "question": sample["question"],
            "reference": sample["answer"],
            "prediction": state.get("answer", ""),
            "has_answer": sample["has_answer"],
            "context_mode": args.context_mode,
            "retriever": args.retriever if args.context_mode == "retrieved" else None,
            "prompt_mode": args.prompt_mode,
            "retrieved_context_id": state.get("context_id"),
            "retrieval_score": state.get("retrieval_score"),
            "retrieval_source": state.get("retrieval_source"),
        })
        print(f"[{index}/{len(test_data)}] {state.get('answer', '')[:120]}")

    metrics = evaluate_by_answer_status(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = vars(args).copy()
    config.update({
        "architecture": "single_agent_langgraph",
        "device": str(device),
        "test_examples": len(test_data),
        "train_examples": len(train_data),
        "resolved_prompt": str(prompt_path),
        "few_shot_examples_used": (
            args.few_shot_examples if args.prompt_mode == "few-shot" else 0
        ),
    })
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
