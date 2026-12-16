"""Five role-specialized agents coordinated with LangGraph.

Each role owns its prompt, decision policy and bounded execution loop. The
Extractor is an agent: it decides retrieval queries, invokes fallback_v3,
judges evidence coverage and can reformulate a query.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.single_agent import normalize_answer


def _json_object(raw: str) -> dict[str, Any]:
    """Extract the first complete JSON object, tolerating surrounding prose."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(raw):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


class QAState(TypedDict, total=False):
    question: str
    plan: dict[str, Any]
    subtasks: list[str]
    evidence: list[dict[str, Any]]
    draft_answer: str
    validation: dict[str, Any]
    final_answer: str
    retry_count: int
    trace: list[dict[str, Any]]


class Agent:
    """Base role with a shared text-generation backend."""

    role = "agent"

    def __init__(self, llm: Any, max_new_tokens: int = 256) -> None:
        self.llm = llm
        self.max_new_tokens = max_new_tokens

    def ask(self, instruction: str, question: str, context: str = "") -> str:
        return self.llm.generate(
            question=question,
            context=context,
            system_prompt=instruction,
        ).strip()

    @staticmethod
    def record(state: QAState, role: str, **payload: Any) -> list[dict[str, Any]]:
        return [*state.get("trace", []), {"agent": role, **payload}]


class PlannerAgent(Agent):
    """Infers the information need and chooses a retrieval strategy."""

    role = "planner"

    def run(self, state: QAState) -> dict[str, Any]:
        prompt = (
            "You are the Planner agent. Analyze the question, identify the goal, "
            "the facts needed and dependencies. Decide whether multiple aspects "
            "must be investigated. Do not answer. Return JSON with keys goal, "
            "information_needs (array), strategy, needs_multiple_steps (boolean)."
        )
        raw = self.ask(prompt, state["question"])
        plan = _json_object(raw) or {
            "goal": raw,
            "information_needs": [state["question"]],
            "strategy": "Search for directly relevant evidence.",
            "needs_multiple_steps": False,
        }
        needs = plan.get("information_needs")
        if not isinstance(needs, list) or not needs:
            plan["information_needs"] = [state["question"]]
        return {
            "plan": plan,
            "trace": self.record(state, self.role, decision=plan),
        }


class StepDefinerAgent(Agent):
    """Turns the plan into independently searchable subtasks."""

    role = "step_definer"

    def __init__(self, llm: Any, max_steps: int = 3) -> None:
        super().__init__(llm)
        self.max_steps = max_steps

    def run(self, state: QAState) -> dict[str, Any]:
        prompt = (
            "You are the Step Definer agent. Convert the plan into 1 to "
            f"{self.max_steps} focused, non-overlapping retrieval questions. "
            "Use the smallest useful decomposition. Return JSON: "
            '{"steps": ["query 1", "query 2"]}. Do not answer.'
        )
        raw = self.ask(
            prompt,
            state["question"],
            json.dumps(state.get("plan", {}), ensure_ascii=False),
        )
        parsed = _json_object(raw)
        steps = parsed.get("steps", [])
        if not isinstance(steps, list):
            steps = []
        steps = [x.strip() for x in steps if isinstance(x, str) and x.strip()]
        if not steps:
            steps = [state["question"]]
        steps = list(dict.fromkeys(steps))[: self.max_steps]
        return {
            "subtasks": steps,
            "trace": self.record(state, self.role, subtasks=steps),
        }


class ExtractorAgent(Agent):
    """Autonomously searches, assesses coverage and reformulates retrieval."""

    role = "extractor"

    def __init__(self, llm: Any, retriever: Any, max_queries: int = 2) -> None:
        super().__init__(llm)
        self.retriever = retriever
        self.max_queries = max_queries

    def run(self, state: QAState) -> dict[str, Any]:
        question = state["question"]
        plan = state.get("plan", {})
        pending = list(state.get("subtasks", [])) or [question]
        evidence: list[dict[str, Any]] = list(state.get("evidence", []))
        seen: set[str] = {str(item.get("context_id") or item.get("context")) for item in evidence}
        decisions: list[dict[str, Any]] = []

        for task in pending:
            query = task
            for attempt in range(self.max_queries):
                result = self.retriever.retrieve(query) or {}
                context = str(result.get("context") or "").strip()
                context_id = str(result.get("context_id") or "")
                key = context_id or context
                if context and key not in seen:
                    seen.add(key)
                    evidence.append({
                        "id": f"E{len(evidence) + 1}",
                        "query": query,
                        "context": context,
                        "context_id": result.get("context_id"),
                        "source": result.get("source"),
                        "score": result.get("score"),
                        "metadata": result.get("metadata", {}),
                    })

                compact = [
                    {"id": item["id"], "context": item["context"][:1800]}
                    for item in evidence
                ]
                decision_prompt = (
                    "Role: evidence-retrieval agent. Decide only whether the supplied "
                    "passages explicitly contain the fact needed for the current subtask. "
                    "Related names or topic overlap are not enough. If the answer is "
                    "present, use coverage=sufficient. Otherwise use insufficient and "
                    "give one different, focused search query. Return exactly one JSON "
                    "object and no prose: "
                    '{"coverage":"sufficient|insufficient","next_query":"...","reason":"..."} '
                    "Use an empty next_query when sufficient. Never answer the question."
                )
                raw = self.ask(
                    decision_prompt,
                    question,
                    json.dumps({
                        "plan": plan,
                        "current_subtask": task,
                        "evidence": compact,
                        "attempt": attempt + 1,
                    }, ensure_ascii=False),
                )
                decision = _json_object(raw)
                decisions.append({
                    "task": task,
                    "query": query,
                    "attempt": attempt + 1,
                    "decision": decision or {"raw": raw},
                })
                if decision.get("coverage") == "sufficient":
                    break
                next_query = decision.get("next_query")
                if not isinstance(next_query, str) or not next_query.strip():
                    break
                if next_query.strip().casefold() == query.casefold():
                    break
                query = next_query.strip()

        return {
            "evidence": evidence,
            "trace": self.record(
                state, self.role, queries=decisions, evidence_count=len(evidence)
            ),
        }


class SynthesizerAgent(Agent):
    """Produces a concise answer and links claims to evidence identifiers."""

    role = "synthesizer"

    def run(self, state: QAState) -> dict[str, Any]:
        extraction_trace = next(
            (item for item in reversed(state.get("trace", []))
             if item.get("agent") == "extractor"),
            {},
        )
        query_decisions = extraction_trace.get("queries", [])
        coverage = [
            decision.get("decision", {}).get("coverage", "unknown")
            for decision in query_decisions
        ]
        prompt = (
            "Role: evidence-grounded answer synthesizer. Answer briefly using only "
            "the supplied evidence. Do not use parametric knowledge. If no passage "
            "directly supports the requested fact, return exactly <ABSTAIN>. "
            "Do not infer a fact from a related topic. Output only the answer, "
            "without reasoning, preamble, or evidence citations."
        )
        evidence = json.dumps({
            "extractor_coverage": coverage,
            "evidence": state.get("evidence", []),
        }, ensure_ascii=False)
        answer = normalize_answer(self.ask(prompt, state["question"], evidence))
        if not state.get("evidence"):
            answer = ""
        return {
            "draft_answer": answer,
            "trace": self.record(
                state, self.role, draft_answer=answer
            ),
        }


class ValidatorAgent(Agent):
    """Checks each factual claim against the evidence and decides next action."""

    role = "validator"

    def run(self, state: QAState) -> dict[str, Any]:
        prompt = (
            "Role: strict factual validator. Compare the proposed answer with the "
            "provided passages only. Approve only if every factual part is directly "
            "entailed by at least one passage. Reject unsupported, contradicted, or "
            "speculative claims. An empty answer is acceptable when evidence is "
            "insufficient. Return exactly one valid JSON object, with no markdown, "
            "reasoning, or text before/after it, using this schema: "
            '{"supported":true,"issues":[],"follow_up_queries":[]} '
            "The supported value must be a JSON boolean. Keep arrays short."
        )
        payload = json.dumps({
            "draft_answer": state.get("draft_answer", ""),
            "evidence": state.get("evidence", []),
        }, ensure_ascii=False)
        raw = self.ask(prompt, state["question"], payload)
        validation = _json_object(raw)
        if validation.get("supported") not in (True, False):
            repair_prompt = (
                "Convert the validation decision into exactly one valid JSON object "
                'with keys "supported" (boolean), "issues" (array of strings), and '
                '"follow_up_queries" (array of strings). Do not add any prose. '
                "If the supplied text clearly concludes the answer is supported, "
                "set supported=true; otherwise false."
            )
            repaired = self.ask(
                repair_prompt,
                state["question"],
                json.dumps({"validator_output": raw, "draft_answer":
                    state.get("draft_answer", "")}, ensure_ascii=False),
            )
            validation = _json_object(repaired)
        if validation.get("supported") not in (True, False):
            validation = {
                "supported": False,
                "issues": ["Validator output was not valid JSON after repair."],
                "follow_up_queries": [],
                "raw": raw,
            }
        validation.setdefault("issues", [])
        validation.setdefault("follow_up_queries", [])
        if not isinstance(validation["issues"], list):
            validation["issues"] = [str(validation["issues"])]
        if not isinstance(validation["follow_up_queries"], list):
            validation["follow_up_queries"] = []
        return {
            "validation": validation,
            "trace": self.record(
                state, self.role, validation=validation
            ),
        }


class MultiAgentPipeline:
    """LangGraph orchestrator for five autonomous, bounded role agents."""

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        max_steps: int = 3,
        max_extractor_queries: int = 2,
        max_validation_retries: int = 1,
    ) -> None:
        self.planner = PlannerAgent(llm)
        self.step_definer = StepDefinerAgent(llm, max_steps=max_steps)
        self.extractor = ExtractorAgent(
            llm, retriever, max_queries=max_extractor_queries
        )
        self.synthesizer = SynthesizerAgent(llm)
        self.validator = ValidatorAgent(llm)
        self.max_validation_retries = max_validation_retries
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(QAState)
        graph.add_node("planner", self.planner.run)
        graph.add_node("step_definer", self.step_definer.run)
        graph.add_node("extractor", self.extractor.run)
        graph.add_node("synthesizer", self.synthesizer.run)
        graph.add_node("validator", self.validator.run)
        graph.add_node("prepare_retry", self._prepare_retry)
        graph.add_edge(START, "planner")
        graph.add_edge("planner", "step_definer")
        graph.add_edge("step_definer", "extractor")
        graph.add_edge("extractor", "synthesizer")
        graph.add_edge("synthesizer", "validator")
        graph.add_conditional_edges(
            "validator",
            self._after_validation,
            {"retry": "prepare_retry", "finish": END},
        )
        graph.add_edge("prepare_retry", "extractor")
        return graph.compile()

    def _after_validation(self, state: QAState) -> str:
        validation = state.get("validation", {})
        retries = state.get("retry_count", 0)
        if validation.get("supported") is True:
            return "finish"
        if retries < self.max_validation_retries and validation.get("follow_up_queries"):
            return "retry"
        return "finish"

    def _prepare_retry(self, state: QAState) -> dict[str, Any]:
        # Kept explicit in the graph state; retry queries are consumed by the
        # extractor through appended subtasks on the next pass.
        queries = state.get("validation", {}).get("follow_up_queries", [])
        queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
        return {
            "subtasks": queries or [state["question"]],
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def run(self, question: str) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        initial: QAState = {
            "question": question.strip(),
            "retry_count": 0,
            "trace": [],
            "evidence": [],
        }
        state = self.graph.invoke(initial)
        validation = state.get("validation", {})
        answer = state.get("draft_answer", "") if validation.get("supported") else ""
        return {
            "question": question.strip(),
            "answer": normalize_answer(answer),
            "evidence": state.get("evidence", []),
            "validation": validation,
            "trace": state.get("trace", []),
        }
