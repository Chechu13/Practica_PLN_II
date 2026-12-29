"""Up to five role-specialized agents coordinated with LangGraph.

Each role owns its prompt, decision policy and bounded execution loop. The
Extractor invokes fallback_v3 but only retains evidence relevant to the
current subtask; an empty retrieval can never be considered sufficient.
"""
from __future__ import annotations

import json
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
    rejected_draft: str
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
        self.invalid_json_calls = 0

    def ask(self, instruction: str, question: str, context: str = "") -> str:
        return self.llm.generate(
            question=question,
            context=context,
            system_prompt=instruction,
        ).strip()

    def ask_json(
        self, required_key: str, instruction: str, question: str, context: str = ""
    ) -> dict[str, Any]:
        """Pide un JSON y cuenta las respuestas que no traen la clave pedida.

        El recuento solo sirve para el análisis: no cambia lo que se devuelve.
        """
        parsed = _json_object(self.ask(instruction, question, context))
        if required_key not in parsed:
            self.invalid_json_calls += 1
        return parsed

    @staticmethod
    def record(state: QAState, role: str, **payload: Any) -> list[dict[str, Any]]:
        return [*state.get("trace", []), {"agent": role, **payload}]


def _default_plan(question: str) -> dict[str, Any]:
    """Plan de un solo paso: buscar directamente la pregunta original."""
    return {
        "goal": question,
        "information_needs": [question],
        "strategy": "Retrieve evidence directly relevant to the question.",
        "needs_multiple_steps": False,
    }


class PlannerAgent(Agent):
    """Infers the information need and chooses a retrieval strategy."""

    role = "planner"

    def __init__(self, llm: Any, skip: bool = False) -> None:
        super().__init__(llm)
        self.skip = skip

    def run(self, state: QAState) -> dict[str, Any]:
        if self.skip:
            plan = _default_plan(state["question"])
            return {
                "plan": plan,
                "trace": self.record(state, self.role, decision=plan, skipped=True),
            }
        prompt = (
            "You are the Planner agent. Identify exactly what information is "
            "needed to answer the question. Prefer one direct information need "
            "for a simple factual question. Set needs_multiple_steps=true only "
            "when the question requires two or more independent facts or "
            "dependent research steps. Do not invent subquestions and do not "
            "answer. Return JSON with keys goal, information_needs (array), "
            "strategy, needs_multiple_steps (boolean)."
        )
        plan = self.ask_json("information_needs", prompt, state["question"]) or (
            _default_plan(state["question"])
        )
        needs = plan.get("information_needs")
        if not isinstance(needs, list) or not needs:
            plan["information_needs"] = [state["question"]]
        plan["information_needs"] = [
            item.strip() for item in plan["information_needs"]
            if isinstance(item, str) and item.strip()
        ] or [state["question"]]
        plan["needs_multiple_steps"] = (
            plan.get("needs_multiple_steps") is True
            and len(plan["information_needs"]) > 1
        )
        return {
            "plan": plan,
            "trace": self.record(state, self.role, decision=plan),
        }


class StepDefinerAgent(Agent):
    """Turns the plan into independently searchable subtasks."""

    role = "step_definer"

    def __init__(
        self, llm: Any, max_steps: int = 3, skip_single_step: bool = False
    ) -> None:
        super().__init__(llm)
        self.max_steps = max_steps
        self.skip_single_step = skip_single_step

    def run(self, state: QAState) -> dict[str, Any]:
        single_step = state.get("plan", {}).get("needs_multiple_steps") is not True
        if self.skip_single_step and single_step:
            # Con un solo paso, la respuesta del modelo se descartaría más abajo.
            steps = [state["question"]]
            return {
                "subtasks": steps,
                "trace": self.record(state, self.role, subtasks=steps, skipped=True),
            }
        prompt = (
            "You are the Step Definer agent. Create the smallest useful set of "
            "non-overlapping retrieval questions. For a simple question, return "
            "exactly one step that preserves the requested fact. Split only if "
            "the plan contains genuinely independent information needs or a "
            "dependency that must be resolved first. Do not turn one question "
            "into paraphrases. Return JSON: {\"steps\":[...]}. Do not answer."
        )
        parsed = self.ask_json(
            "steps",
            prompt,
            state["question"],
            json.dumps(state.get("plan", {}), ensure_ascii=False),
        )
        steps = parsed.get("steps", [])
        if not isinstance(steps, list):
            steps = []
        steps = [
            item.strip() for item in steps
            if isinstance(item, str) and item.strip()
        ]
        steps = list(dict.fromkeys(steps))[: self.max_steps]
        if not steps:
            steps = [state["question"]]
        # A simple plan must not be expanded into model-invented subtasks.
        if single_step:
            steps = [state["question"]]
        return {
            "subtasks": steps,
            "trace": self.record(state, self.role, subtasks=steps),
        }


class ExtractorAgent(Agent):
    """Searches, judges subtask-specific evidence and reformulates queries."""

    role = "extractor"

    def __init__(
        self, llm: Any, retriever: Any, max_queries: int = 2, n_passages: int = 1
    ) -> None:
        super().__init__(llm)
        self.retriever = retriever
        self.max_queries = max_queries
        self.n_passages = n_passages

    def _find_candidates(
        self, query: str, evidence: list[dict[str, Any]], known: set[str]
    ) -> list[dict[str, Any]]:
        """Busca y devuelve los pasajes que aún no están en la evidencia."""
        options = {"n_passages": self.n_passages} if self.n_passages > 1 else {}
        result = self.retriever.retrieve(query, **options) or {}
        # Se sigue desde el id más alto y no desde len(evidence): si de tres
        # candidatos solo se aceptó C3, contar evidencias volvería a dar C3.
        last_id = max((int(item["id"][1:]) for item in evidence), default=0)
        candidates: list[dict[str, Any]] = []
        for passage in [result, *result.get("alternatives", [])]:
            context = str(passage.get("context") or "").strip()
            if context and context not in known:
                candidates.append({
                    "id": f"C{last_id + len(candidates) + 1}",
                    "query": query,
                    "context": context,
                    "context_id": passage.get("context_id"),
                    "source": passage.get("source"),
                    "score": passage.get("score"),
                    "metadata": passage.get("metadata", {}),
                })
        return candidates

    def _assess_evidence(
        self, question: str, plan: dict[str, Any], task: str,
        candidates: list[dict[str, Any]], attempt: int,
    ) -> dict[str, Any]:
        # Deterministic guard: the LLM cannot approve an empty evidence set.
        if not candidates:
            return {
                "coverage": "insufficient",
                "relevant_ids": [],
                "next_query": "",
                "reason": "No non-empty passages were retrieved.",
            }
        prompt = (
            "You are the evidence assessment part of the Extractor agent. "
            "Assess ONLY the current subtask, not the general topic. A passage "
            "is relevant only if it contains information that directly helps "
            "answer this exact subtask. Shared names, broad topic overlap, or "
            "a passage about a different entity/person are not evidence. "
            "Return relevant_ids containing only passage IDs that directly "
            "support the requested fact. Set coverage=sufficient only when "
            "those passages contain the fact needed; otherwise insufficient "
            "and propose one focused alternative query. Never answer. "
            "Return one JSON object with coverage, relevant_ids, next_query, reason."
        )
        decision = self.ask_json(
            "coverage",
            prompt,
            question,
            json.dumps({
                "plan": plan,
                "current_subtask": task,
                "candidate_passages": [
                    {"id": item["id"], "context": item["context"][:1800]}
                    for item in candidates
                ],
                "attempt": attempt,
            }, ensure_ascii=False),
        )
        valid_ids = {item["id"] for item in candidates}
        relevant_ids = decision.get("relevant_ids", [])
        if not isinstance(relevant_ids, list):
            relevant_ids = []
        relevant_ids = [
            item for item in relevant_ids
            if isinstance(item, str) and item in valid_ids
        ]
        # Coverage cannot be sufficient without explicitly identified evidence.
        if not relevant_ids or decision.get("coverage") != "sufficient":
            decision["coverage"] = "insufficient"
        else:
            decision["coverage"] = "sufficient"
        decision["relevant_ids"] = relevant_ids
        return decision

    def run(self, state: QAState) -> dict[str, Any]:
        question = state["question"]
        plan = state.get("plan", {})
        pending = list(state.get("subtasks", [])) or [question]
        evidence: list[dict[str, Any]] = list(state.get("evidence", []))
        # Se comparan los textos: una misma URL puede dar fragmentos distintos y
        # un mismo texto puede llegar desde varias.
        known = {item["context"] for item in evidence}
        decisions: list[dict[str, Any]] = []

        for task in pending:
            query = task
            task_covered = False
            for attempt in range(self.max_queries):
                candidates = self._find_candidates(query, evidence, known)
                # Reassess accepted passages against every current subtask.
                # This allows one passage to support multiple facts, but never
                # assumes relevance merely because it was accepted earlier.
                task_candidates = [*evidence, *candidates]
                decision = self._assess_evidence(
                    question, plan, task, task_candidates, attempt + 1
                )
                relevant = set(decision.get("relevant_ids", []))
                # Los pasajes de evidence ya están guardados: solo se añaden nuevos.
                for item in candidates:
                    if item["id"] in relevant:
                        known.add(item["context"])
                        evidence.append(item)
                task_covered = decision.get("coverage") == "sufficient"
                entry = {
                    "task": task,
                    "query": query,
                    "attempt": attempt + 1,
                    "decision": decision,
                }
                if self.n_passages > 1:
                    # Relaciona los ids de relevant_ids con los pasajes vistos;
                    # sus textos están en retrievals.
                    entry["candidates"] = [
                        {"id": item["id"], "context_id": item["context_id"]}
                        for item in task_candidates
                    ]
                decisions.append(entry)
                if task_covered:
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


SYNTHESIZER_PROMPT = (
    "You are the QA/Synthesizer agent. Answer the exact question briefly "
    "using only the supplied passages. Every factual detail must be "
    "supported by those passages. Focus on the requested entity and "
    "attribute; do not substitute a related person, company, place, or "
    "concept. Do not add general background or guesses. If the evidence "
    "does not directly contain the answer, output exactly <ABSTAIN>. "
    "Output only the answer."
)


class SynthesizerAgent(Agent):
    """Produces a concise answer using only accepted evidence."""

    role = "synthesizer"

    def __init__(self, llm: Any, prompt: str = SYNTHESIZER_PROMPT) -> None:
        super().__init__(llm)
        self.prompt = prompt

    def run(self, state: QAState) -> dict[str, Any]:
        evidence_items = state.get("evidence", [])
        answer = ""
        if evidence_items:
            answer = normalize_answer(self.ask(
                self.prompt,
                state["question"],
                json.dumps({"evidence": evidence_items}, ensure_ascii=False),
            ))
        if answer.strip().casefold() in {"<abstain>", "abstain", "n/a"}:
            answer = ""
        return {
            "draft_answer": answer,
            "trace": self.record(state, self.role, draft_answer=answer),
        }


def _normalize_draft(draft: str) -> str:
    """Iguala mayúsculas y espacios, y quita como mucho un punto final.

    Conserva los demás símbolos: ``C++`` y ``C#`` son respuestas distintas.
    """
    return " ".join(draft.casefold().split()).removesuffix(".")


class ValidatorAgent(Agent):
    """Checks the answer against concrete evidence and decides next action."""

    role = "validator"

    def __init__(
        self, llm: Any, accept_repeated_draft: bool = False, skip: bool = False
    ) -> None:
        super().__init__(llm)
        self.accept_repeated_draft = accept_repeated_draft
        self.skip = skip

    def _is_repeated(self, draft: str, state: QAState) -> bool:
        """Indica si el borrador es el mismo que se rechazó antes del reintento."""
        normalized = _normalize_draft(draft)
        return bool(normalized) and normalized == _normalize_draft(
            state.get("rejected_draft", "")
        )

    def run(self, state: QAState) -> dict[str, Any]:
        if self.skip:
            # Sin "supported": nadie ha comprobado el borrador. Al no haber
            # consultas de seguimiento, tampoco hay reintento.
            validation = {"skipped": True}
            return {
                "validation": validation,
                "trace": self.record(state, self.role, validation=validation),
            }
        draft = state.get("draft_answer", "").strip()
        evidence = state.get("evidence", [])
        if not draft:
            validation = {
                "supported": False,
                "issues": ["No answer was produced."],
                "follow_up_queries": [],
            }
            return {
                "validation": validation,
                "trace": self.record(state, self.role, validation=validation),
            }
        if not evidence:
            validation = {
                "supported": False,
                "issues": ["There is no evidence to support the answer."],
                "follow_up_queries": [],
            }
            return {
                "validation": validation,
                "trace": self.record(state, self.role, validation=validation),
            }
        if self.accept_repeated_draft and self._is_repeated(draft, state):
            validation = {
                "supported": True,
                "issues": [],
                "follow_up_queries": [],
                "accepted_by_repetition": True,
            }
            return {
                "validation": validation,
                "trace": self.record(state, self.role, validation=validation),
            }

        prompt = (
            "You are the Validator agent. Verify the proposed answer against "
            "the passages. Approve only when every factual claim directly "
            "follows from at least one supplied passage and refers to the same "
            "entity and attribute asked about. Topic similarity is not support. "
            "Reject unsupported, contradicted, ambiguous, or overgeneralized "
            "claims. If rejected, provide up to two precise follow-up retrieval "
            "queries that could resolve the issue. Return exactly JSON with "
            "supported (boolean), issues (array of strings), "
            "follow_up_queries (array of strings)."
        )
        payload = json.dumps({
            "draft_answer": draft,
            "evidence": evidence,
        }, ensure_ascii=False)
        validation = self.ask_json(
            "supported", prompt, state["question"], payload
        )
        if validation.get("supported") not in (True, False):
            validation = {
                "supported": False,
                "issues": ["Validator returned an invalid decision."],
                "follow_up_queries": [],
            }
        validation.setdefault("issues", [])
        validation.setdefault("follow_up_queries", [])
        if not isinstance(validation["issues"], list):
            validation["issues"] = [str(validation["issues"])]
        if not isinstance(validation["follow_up_queries"], list):
            validation["follow_up_queries"] = []
        validation["follow_up_queries"] = [
            query.strip() for query in validation["follow_up_queries"]
            if isinstance(query, str) and query.strip()
        ][:2]
        return {
            "validation": validation,
            "trace": self.record(state, self.role, validation=validation),
        }


class MultiAgentPipeline:
    """LangGraph orchestrator for up to five autonomous, bounded role agents."""

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        max_steps: int = 3,
        max_extractor_queries: int = 2,
        max_validation_retries: int = 1,
        synthesizer_prompt: str = SYNTHESIZER_PROMPT,
        extractor_passages: int = 1,
        accept_repeated_draft: bool = False,
        skip_step_definer: bool = False,
        skip_planner: bool = False,
        skip_validator: bool = False,
    ) -> None:
        self.planner = PlannerAgent(llm, skip=skip_planner)
        # El plan por defecto tiene un solo paso: no hay nada que dividir.
        self.step_definer = StepDefinerAgent(
            llm, max_steps=max_steps,
            skip_single_step=skip_step_definer or skip_planner,
        )
        self.extractor = ExtractorAgent(
            llm, retriever, max_queries=max_extractor_queries,
            n_passages=extractor_passages,
        )
        self.synthesizer = SynthesizerAgent(llm, synthesizer_prompt)
        self.validator = ValidatorAgent(llm, accept_repeated_draft, skip=skip_validator)
        self.agents = (
            self.planner, self.step_definer, self.extractor,
            self.synthesizer, self.validator,
        )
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
        queries = state.get("validation", {}).get("follow_up_queries", [])
        queries = [
            query.strip() for query in queries
            if isinstance(query, str) and query.strip()
        ]
        return {
            "subtasks": queries or [state["question"]],
            "draft_answer": "",
            "rejected_draft": state.get("draft_answer", ""),
            "validation": {},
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
        for agent in self.agents:
            agent.invalid_json_calls = 0
        state = self.graph.invoke(initial)
        validation = state.get("validation", {})
        accepted = self.validator.skip or validation.get("supported")
        answer = state.get("draft_answer", "") if accepted else ""
        return {
            "question": question.strip(),
            "answer": normalize_answer(answer),
            "evidence": state.get("evidence", []),
            "validation": validation,
            "trace": state.get("trace", []),
            "invalid_json_calls": sum(
                agent.invalid_json_calls for agent in self.agents
            ),
        }
