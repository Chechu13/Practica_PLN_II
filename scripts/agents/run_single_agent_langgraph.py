"""Evalúa el flujo RAG de agente único orquestado con LangGraph.

Esta comparación arquitectónica con run_single_agent.py conserva el
comportamiento de recuperación y generación para atribuir las diferencias a
la orquestación o al entorno de ejecución, no a otra estrategia de respuesta.
"""
from __future__ import annotations

from typing import Any, TypedDict

import torch
from langgraph.graph import END, START, StateGraph

from scripts.agents.run_outputs import (
    check_output_dir,
    describe_packages,
    run_evaluation,
)
from scripts.agents.run_single_agent import (
    HuggingFaceGenerator,
    build_system_prompt,
    build_retriever,
    check_no_prompt_overlap,
    check_web_cache,
    describe_code_version,
    describe_model,
    load_splits,
    parse_args,
    read_question_ids,
    ROOT,
    select_evaluation_data,
)
from scripts.experiments.infer_and_evaluate import load_model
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
    """Construye el grafo de recuperación y respuesta o abstención."""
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
        # Igual que SingleAgent, si la recuperación está activa y no hay
        # evidencia, se abstiene sin llamar al LLM.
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
        ROOT / "prompts"
        / ("few_shot.md" if args.prompt_mode == "few-shot" else "primer.md")
    )
    if not prompt_path.is_file():
        raise FileNotFoundError(f"No existe el prompt: {prompt_path}")
    system_prompt = build_system_prompt(
        prompt_path, args.prompt_mode, train_data,
        args.few_shot_examples, args.seed,
    )
    question_ids = read_question_ids(args.train_question_ids)
    evaluated_split, evaluation_data = select_evaluation_data(
        train_data, test_data, args.pilot_train_examples, args.seed,
        question_ids=question_ids,
    )
    check_no_prompt_overlap(evaluation_data, system_prompt)
    check_web_cache(evaluated_split, args.web_cache)
    check_output_dir(args.output_dir)
    code_version = describe_code_version()

    retriever = None
    if args.context_mode == "retrieved":
        retriever = build_retriever(
            args.retriever, args.context_index, device, args.web_cache
        )

    model, tokenizer = load_model(
        args.model, args.adapter, device, args.load_in_4bit
    )
    generator = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens
    )
    app = build_agent_graph(generator, retriever, system_prompt)

    config = vars(args).copy()
    config.update({
        "architecture": "single_agent_langgraph",
        "device": str(device),
        "test_examples": len(test_data),
        "train_examples": len(train_data),
        "evaluated_split": evaluated_split,
        "evaluated_examples": len(evaluation_data),
        "question_ids": question_ids,
        "web_cache_used": args.web_cache is not None,
        **describe_model(model, args.model, args.load_in_4bit),
        **code_version,
        "package_versions": describe_packages(),
        "resolved_prompt": str(prompt_path),
        "few_shot_examples_used": (
            args.few_shot_examples if args.prompt_mode == "few-shot" else 0
        ),
    })

    def answer_question(question: str) -> dict[str, Any]:
        state = app.invoke({"question": question})
        return {
            "prediction": state.get("answer", ""),
            "context_mode": args.context_mode,
            "retriever": args.retriever if args.context_mode == "retrieved" else None,
            "prompt_mode": args.prompt_mode,
            "retrieved_context_id": state.get("context_id"),
            "retrieval_score": state.get("retrieval_score"),
            "retrieval_source": state.get("retrieval_source"),
        }

    run_evaluation(
        evaluation_data, answer_question, generator, retriever, args.output_dir, config
    )


if __name__ == "__main__":
    main()
