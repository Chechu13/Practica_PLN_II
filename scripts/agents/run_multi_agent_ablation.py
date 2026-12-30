"""Run five controlled multi-agent ablations for factual QA.

Variants:
- rag_baseline: one retrieval + one answer-generation call.
- multi_no_validator: planner, step definer, extractor and synthesizer.
- multi_full: all five roles, with bounded validation/retrieval retries.
- multi_no_planner: fixed task framing, remaining roles enabled.
- multi_no_step_definer: planner creates a single retrieval task.

All variants share the same model, adapter, prompt, test split and retriever.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.run_single_agent import (  # noqa: E402
    HuggingFaceGenerator,
    build_retriever,
    build_system_prompt,
    load_splits,
)
from scripts.experiments.infer_and_evaluate import (  # noqa: E402
    evaluate_by_answer_status,
    load_model,
)
from src.agents.single_agent import normalize_answer  # noqa: E402


VARIANTS = (
    "rag_baseline",
    "multi_no_validator",
    "multi_full",
    "multi_no_planner",
    "multi_no_step_definer",
)

PLANNER_PROMPT = """You are the Planner in a factual question-answering multi-agent system.
Analyze the user's question. Identify its information need and propose a short strategy.
Do not answer the question and do not invent facts.
Return only JSON: {"goal": "...", "strategy": "...", "needs_multiple_steps": true/false}.
Question: {question}"""

STEP_PROMPT = """You are the Step Definer. Break the information need into 1 to {max_steps}
small, independently searchable retrieval questions. Keep them focused and avoid
answering them. Return only JSON: {"steps": ["...", "..."]}.
Question: {question}
Planner analysis: {plan}"""

SYNTHESIS_PROMPT = """You are the QA Synthesizer in a factual question-answering system.
Answer the question using ONLY the evidence below. If evidence is insufficient or
does not support an answer, return exactly an empty string: "".
Return only a concise answer, with no explanation.
Question: {question}
Plan: {plan}
Evidence:
{evidence}"""

VALIDATOR_PROMPT = """You are the Validator in a factual question-answering system.
Check whether the proposed answer is directly supported by the supplied evidence.
An empty answer is acceptable when the evidence is insufficient. Do not use outside
knowledge. Return ONLY JSON with this schema:
{"supported": true/false, "issues": ["specific missing evidence or contradiction"]}.
Question: {question}
Proposed answer: {answer}
Evidence:
{evidence}"""


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON even if the model wraps it in a Markdown code fence."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _call(generator: HuggingFaceGenerator, prompt: str) -> str:
    return generator.generate(
        question="",
        context="",
        system_prompt=prompt,
    ).strip()


class MultiAgentPipeline:
    """Role-specialized LLM calls with a shared retriever and bounded retries."""

    def __init__(
        self,
        generator: HuggingFaceGenerator,
        retriever: Any,
        answer_prompt: str,
        variant: str,
        max_steps: int = 3,
        max_retries: int = 1,
    ) -> None:
        self.generator = generator
        self.retriever = retriever
        self.answer_prompt = answer_prompt
        self.variant = variant
        self.max_steps = max_steps
        self.max_retries = max_retries

    def _retrieve(self, query: str) -> dict[str, Any]:
        result = self.retriever.retrieve(query) if self.retriever else {}
        return result or {"context": "", "context_id": None, "score": None, "source": "none"}

    def run(self, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        trace: dict[str, Any] = {"planner": None, "steps": [], "validation": []}

        if self.variant == "rag_baseline":
            retrieved = self._retrieve(question)
            evidence = str(retrieved.get("context") or "")
            answer = ""
            if evidence.strip():
                answer = normalize_answer(self.generator.generate(
                    question, evidence, self.answer_prompt
                ))
            trace.update({
                "retrieved_contexts": [retrieved],
                "planner": "disabled",
                "step_definer": "disabled",
                "validator": "disabled",
            })
            return self._result(question, answer, evidence, trace, started)

        # Planner: infer the goal and a high-level retrieval strategy.
        if self.variant == "multi_no_planner":
            plan = "Answer the factual question using retrieved evidence."
            trace["planner"] = "disabled; fixed task framing"
        else:
            raw_plan = _call(
                self.generator,
                PLANNER_PROMPT.format(question=question),
            )
            parsed_plan = _extract_json(raw_plan)
            plan = json.dumps(parsed_plan, ensure_ascii=False) if parsed_plan else raw_plan
            trace["planner"] = parsed_plan or {"raw": raw_plan}

        # Step Definer: convert the plan into focused retrieval subquestions.
        if self.variant == "multi_no_step_definer":
            steps = [question]
            trace["step_definer"] = "disabled; original question used"
        else:
            raw_steps = _call(
                self.generator,
                STEP_PROMPT.format(
                    max_steps=self.max_steps, question=question, plan=plan
                ),
            )
            parsed_steps = _extract_json(raw_steps)
            proposed = parsed_steps.get("steps", [])
            steps = [
                str(item).strip() for item in proposed
                if isinstance(item, str) and item.strip()
            ][: self.max_steps]
            if not steps:
                steps = [question]
            trace["step_definer"] = {"steps": steps}

        # Extractor: retrieve evidence for every subtask and deduplicate contexts.
        retrieved_items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for step in steps:
            item = self._retrieve(step)
            context = str(item.get("context") or "").strip()
            if context and context not in seen:
                seen.add(context)
                item = {**item, "query": step}
                retrieved_items.append(item)
        trace["retrieved_contexts"] = retrieved_items
        evidence = "\n\n".join(
            f"[Evidence {i}] {item['context']}"
            for i, item in enumerate(retrieved_items, start=1)
        )

        # QA/Synthesizer: combine the retrieved evidence into one concise answer.
        answer = ""
        if evidence:
            answer = normalize_answer(self.generator.generate(
                question, evidence, SYNTHESIS_PROMPT
            ))

        # Validator: verify support and, if necessary, request more evidence once.
        if self.variant == "multi_full":
            for attempt in range(self.max_retries + 1):
                raw_validation = _call(
                    self.generator,
                    VALIDATOR_PROMPT.format(
                        question=question,
                        answer=answer,
                        evidence=evidence or "[No evidence retrieved]",
                    ),
                )
                validation = _extract_json(raw_validation)
                supported = validation.get("supported") is True
                trace["validation"].append({
                    "attempt": attempt + 1,
                    "supported": supported if "supported" in validation else None,
                    "issues": validation.get("issues", []),
                    "raw": raw_validation if not validation else None,
                })
                if supported:
                    break
                if attempt < self.max_retries:
                    extra_query = (
                        "; ".join(str(x) for x in validation.get("issues", []))
                        or question
                    )
                    extra = self._retrieve(f"{question} {extra_query}")
                    extra_context = str(extra.get("context") or "").strip()
                    if extra_context and extra_context not in seen:
                        seen.add(extra_context)
                        retrieved_items.append({**extra, "query": extra_query})
                        evidence = "\n\n".join(
                            f"[Evidence {i}] {item['context']}"
                            for i, item in enumerate(retrieved_items, start=1)
                        )
                        answer = normalize_answer(self.generator.generate(
                            question, evidence, SYNTHESIS_PROMPT
                        ))
                    else:
                        break
            # Fail closed when the validator cannot explicitly approve the answer.
            if not trace["validation"] or trace["validation"][-1]["supported"] is not True:
                answer = ""
        else:
            trace["validator"] = "disabled"

        trace["retrieved_contexts"] = retrieved_items
        return self._result(question, answer, evidence, trace, started)

    @staticmethod
    def _result(
        question: str,
        answer: str,
        evidence: str,
        trace: dict[str, Any],
        started: float,
    ) -> dict[str, Any]:
        return {
            "question": question,
            "answer": answer,
            "evidence": evidence,
            "trace": trace,
            "latency_seconds": round(time.perf_counter() - started, 4),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara cinco variantes de una arquitectura multiagente mediante ablación."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Adaptador LoRA/QLoRA opcional.")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions_train.json")
    parser.add_argument("--contexts", type=Path, default=ROOT / "data" / "contexts.json")
    parser.add_argument("--context-index", type=Path, default=ROOT / "models" / "context_embeddings.pt")
    parser.add_argument("--retriever", default="fallback_v3")
    parser.add_argument("--prompt-mode", choices=("zero-shot", "few-shot"), default="zero-shot")
    parser.add_argument("--few-shot-examples", type=int, default=4)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "agents" / "multi_agent_ablation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if args.max_steps < 1 or args.max_retries < 0:
        raise ValueError("--max-steps debe ser >=1 y --max-retries >=0.")
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Los límites de tokens deben ser positivos.")
    if not args.context_index.is_file():
        raise FileNotFoundError(
            f"No existe el índice {args.context_index}. "
            "Genera el índice local antes de ejecutar el experimento."
        )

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
    prompt_path = args.prompt or (
        ROOT / "prompts" / (
            "few_shot.md" if args.prompt_mode == "few-shot" else "primer.md"
        )
    )
    system_prompt = build_system_prompt(
        prompt_path, args.prompt_mode, train_data,
        args.few_shot_examples, args.seed,
    )
    retriever = build_retriever(args.retriever, args.context_index, device)
    model, tokenizer = load_model(args.model, args.adapter, device)
    generator = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for variant in args.variants:
        print(f"\n=== {variant} ({len(test_data)} preguntas) ===")
        pipeline = MultiAgentPipeline(
            generator, retriever, system_prompt, variant,
            max_steps=args.max_steps, max_retries=args.max_retries,
        )
        rows: list[dict[str, Any]] = []
        for index, sample in enumerate(test_data, start=1):
            result = pipeline.run(sample["question"])
            rows.append({
                "question": sample["question"],
                "reference": sample["answer"],
                "prediction": result["answer"],
                "has_answer": sample["has_answer"],
                "context_mode": "retrieved",
                "retriever": args.retriever,
                "variant": variant,
                "latency_seconds": result["latency_seconds"],
                "trace": result["trace"],
            })
            print(f"[{index}/{len(test_data)}] {result['answer'][:100]}")

        metrics = evaluate_by_answer_status(rows)
        variant_dir = args.output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        (variant_dir / "predictions.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (variant_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary[variant] = metrics
        print(json.dumps(metrics, ensure_ascii=False, indent=2))

    config = vars(args).copy()
    config.update({
        "device_resolved": str(device),
        "train_examples": len(train_data),
        "test_examples": len(test_data),
        "variants_completed": list(args.variants),
        "architecture": "multi_agent_ablation",
    })
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResultados guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
