"""Run and evaluate the single-agent RAG baseline on the test split."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.agents.run_outputs import (  # noqa: E402
    check_output_dir,
    describe_packages,
    run_evaluation,
)
from scripts.experiments.infer_and_evaluate import (  # noqa: E402
    generate_prediction,
    get_stop_token_ids,
    load_model,
)
from src.agents.single_agent import SingleAgent  # noqa: E402
from src.preprocess.preprocess import prepare_dataset  # noqa: E402
from src.retrieval.web_search_recorder import WebSearchRecorder  # noqa: E402


# Ejemplos resueltos que lleva por defecto el prompt few-shot.
DEFAULT_FEW_SHOT_EXAMPLES = 4


class HuggingFaceGenerator:
    """Adapt the project's existing Transformers inference to AnswerGenerator.

    Registra cada llamada al modelo. Como todos los agentes comparten esta
    clase, el recuento es el mismo para uno o para cinco agentes.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        max_length: int,
        max_new_tokens: int,
        enable_thinking: bool | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.calls: list[dict[str, Any]] = []

    def reset_usage(self) -> None:
        """Vacía el registro; se llama antes de cada pregunta."""
        self.calls = []

    def usage(self) -> dict[str, Any]:
        """Resume las llamadas al modelo hechas desde el último reinicio."""
        return {
            "llm_calls": len(self.calls),
            "input_tokens": sum(call["input_tokens"] for call in self.calls),
            "output_tokens": sum(call["output_tokens"] for call in self.calls),
            "truncated_calls": sum(call["truncated"] for call in self.calls),
            "token_limit_calls": sum(call["hit_token_limit"] for call in self.calls),
            "llm_call_details": self.calls,
        }

    def generate(self, question: str, context: str, system_prompt: str) -> str:
        token_usage: dict[str, Any] = {}
        answer, _, _ = generate_prediction(
            self.model,
            self.tokenizer,
            question,
            context,
            system_prompt,
            self.device,
            self.max_length,
            self.max_new_tokens,
            token_usage,
            self.enable_thinking,
        )
        self.calls.append({**token_usage, "raw_output": answer})
        return answer


class SingleContextRetriever:
    """Adapt either local ContextRetriever implementation to the agent API.

    Anota cada recuperación, también las que el sistema descarta después. Es un
    registro para analizar errores: nunca se lee para responder.
    """

    def __init__(
        self, retriever: Any, web_search: WebSearchRecorder | None = None
    ) -> None:
        self.retriever = retriever
        self.web_search = web_search
        self.retrievals: list[dict[str, Any]] = []

    def reset_usage(self) -> None:
        """Vacía el registro; se llama antes de cada pregunta."""
        self.retrievals = []

    def usage(self) -> dict[str, Any]:
        """Devuelve las recuperaciones de la pregunta y su coste de red."""
        searches = [
            search for item in self.retrievals for search in item["web_searches"]
        ]
        live = [item for item in searches if not item["from_cache"]]
        cached = [item for item in searches if item["from_cache"]]
        return {
            "retrievals": self.retrievals,
            "web_searches": len(searches),
            "web_cache_hits": len(cached),
            # Una búsqueda sin resultados y una con error dejan igual al sistema:
            # sin evidencia web. DDGS además no permite distinguirlas.
            "web_failed_searches": sum(item["n_results"] == 0 for item in live),
            # Tiempo esperado de verdad y tiempo que ha ahorrado la caché.
            "network_seconds": round(
                sum(item["network_seconds"] for item in live), 4
            ),
            "cache_saved_seconds": round(
                sum(item["network_seconds"] for item in cached), 4
            ),
        }

    def retrieve(self, question: str, n_passages: int = 1) -> dict[str, Any]:
        # Solo fallback_v3 admite n_passages: a los demás no se les pasa.
        options = {"n_passages": n_passages} if n_passages > 1 else {}
        result = self.retriever.retrieve(question, **options) or {
            "context": "", "context_id": None, "score": 0.0, "source": "none"
        }
        retrieval = {
            "query": question,
            "context": result.get("context"),
            "context_id": result.get("context_id"),
            "source": result.get("source"),
            "score": result.get("score"),
            "web_searches": (
                self.web_search.take_events() if self.web_search else []
            ),
        }
        if "alternatives" in result:
            retrieval["alternatives"] = [
                {key: item[key] for key in ("context", "context_id", "source", "score")}
                for item in result["alternatives"]
            ]
        self.retrievals.append(retrieval)
        # Aquí y no en la búsqueda, porque WebRetriever captura sus errores.
        if self.web_search is not None:
            self.web_search.check_outage()
        return result


def add_pilot_argument(parser: argparse.ArgumentParser) -> None:
    """Añade la opción de prueba, común a los scripts de agentes."""
    parser.add_argument(
        "--pilot-train-examples",
        type=int,
        default=0,
        metavar="N",
        help="Ejecuta N preguntas de train en lugar del split de test (0: test).",
    )


def add_comparison_arguments(parser: argparse.ArgumentParser) -> None:
    """Añade las opciones que deben coincidir al comparar arquitecturas."""
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Carga el modelo en 4 bits NF4 con bitsandbytes (requiere CUDA).",
    )
    parser.add_argument(
        "--web-cache",
        type=Path,
        help="JSON para reutilizar búsquedas web. Solo con preguntas de train.",
    )
    parser.add_argument(
        "--train-question-ids",
        type=Path,
        metavar="ARCHIVO",
        help="Evalúa las preguntas de train de esta lista, en su orden: un "
        "question_id por línea; # inicia un comentario.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa el baseline single-agent sobre el split de test."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", help="Ruta opcional a un adaptador LoRA.")
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data" / "questions_train.json"
    )
    parser.add_argument(
        "--contexts", type=Path, default=ROOT / "data" / "contexts.json"
    )
    parser.add_argument(
        "--context-mode",
        choices=("retrieved", "original", "none"),
        default="retrieved",
        help="Usar contexto recuperado, contexto gold del dataset o ningún contexto.",
    )
    parser.add_argument(
        "--retriever",
        choices=(
            "legacy", "current", "local", "fallback_v3", "local_v2", "fallback",
            "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "hyde",
            "iterative", "parent_child", "context_compression", "agentic",
        ),
        default="legacy",
        help="Estrategia de recuperación que se evaluará.",
    )
    parser.add_argument(
        "--context-index",
        type=Path,
        default=ROOT / "models" / "context_embeddings.pt",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("zero-shot", "few-shot"),
        default="zero-shot",
        help="Prompt básico o few-shot con ejemplos extraídos del train split.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        help="Prompt personalizado. Por defecto se elige según --prompt-mode.",
    )
    parser.add_argument(
        "--few-shot-examples",
        type=int,
        default=DEFAULT_FEW_SHOT_EXAMPLES,
        help="Número de ejemplos few-shot tomados exclusivamente del train split.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=96)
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
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "agents" / "single_agent",
    )
    return parser.parse_args()


def load_splits(
    questions_path: Path,
    contexts_path: Path,
    test_size: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return reproducible train/test splits using the shared evaluation split."""
    dataset = prepare_dataset(str(questions_path), str(contexts_path))
    for position, item in enumerate(dataset):
        # El dataset no trae IDs: se usa la posición en el archivo de preguntas.
        item["question_id"] = f"q{position:03d}"
    train_data, test_data = train_test_split(
        dataset,
        test_size=test_size,
        random_state=seed,
    )
    return list(train_data), list(test_data)


def sample_few_shot_examples(
    train_data: list[dict[str, Any]], n_examples: int, seed: int
) -> list[dict[str, Any]]:
    """Elige los ejemplos del prompt entre las preguntas respondibles de train."""
    eligible = [
        item for item in train_data
        if item.get("has_answer")
        and item.get("has_context")
        and item.get("question")
        and item.get("answer")
        and item.get("context")
    ]
    # Deterministic sampling, isolated from the test split to prevent leakage.
    return random.Random(seed).sample(eligible, min(n_examples, len(eligible)))


def select_pilot_examples(
    train_data: list[dict[str, Any]], n_examples: int
) -> list[dict[str, Any]]:
    """Elige siempre las mismas preguntas de entrenamiento para una prueba.

    Toma las primeras de cada tipo en el orden de la partición, que ya está
    barajada con la semilla. Una de cada cinco (mínimo una) no es respondible,
    para probar también la abstención.
    """
    n_unanswerable = max(1, n_examples // 5)
    n_answerable = n_examples - n_unanswerable
    answerable = [item for item in train_data if item["has_answer"]]
    unanswerable = [item for item in train_data if not item["has_answer"]]
    if n_answerable < 1:
        raise ValueError("--pilot-train-examples debe ser al menos 2.")
    if len(answerable) < n_answerable or len(unanswerable) < n_unanswerable:
        raise ValueError(
            "No hay suficientes preguntas de train para la prueba: se piden "
            f"{n_answerable} respondibles y {n_unanswerable} no respondibles, y "
            f"quedan {len(answerable)} y {len(unanswerable)}."
        )
    return answerable[:n_answerable] + unanswerable[:n_unanswerable]


def read_question_ids(path: Path | None) -> list[str] | None:
    """Lee un ``question_id`` por línea, sin comentarios. Sin archivo, ``None``."""
    if path is None:
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    ids = [line.split("#")[0].strip() for line in lines]
    return [question_id for question_id in ids if question_id]


def select_by_ids(
    question_ids: list[str],
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    """Devuelve las preguntas de train de la lista, en el mismo orden.

    Raises:
        ValueError: Si la lista está vacía o tiene ids repetidos, inexistentes,
            de test o de los ejemplos del prompt few-shot.
    """
    if not question_ids:
        raise ValueError("La lista de --train-question-ids está vacía.")
    train = {item["question_id"]: item for item in train_data}
    test = {item["question_id"] for item in test_data}
    examples = {
        item["question_id"] for item in sample_few_shot_examples(
            train_data, DEFAULT_FEW_SHOT_EXAMPLES, seed
        )
    }
    problems = {
        "repetidos": {i for i in question_ids if question_ids.count(i) > 1},
        "de test": test.intersection(question_ids),
        "de los ejemplos few-shot": examples.intersection(question_ids),
        "inexistentes": set(question_ids) - set(train) - test,
    }
    found = [f"{name}: {sorted(ids)}" for name, ids in problems.items() if ids]
    if found:
        raise ValueError(f"--train-question-ids tiene ids {'; '.join(found)}.")
    return [train[question_id] for question_id in question_ids]


def select_evaluation_data(
    train_data: list[dict[str, Any]],
    test_data: list[dict[str, Any]],
    pilot_examples: int,
    seed: int = 42,
    skip_examples: int = 0,
    question_ids: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Devuelve el nombre de la partición que se ejecuta y sus preguntas.

    En train quita los ejemplos del prompt few-shot en todos los sistemas,
    también en los que no los usan, para que reciban las mismas preguntas.
    ``skip_examples`` quita además las que elegiría una prueba de ese tamaño,
    para obtener una muestra nueva. Con ``question_ids`` se evalúan justo esas
    preguntas de train.
    """
    if question_ids is not None:
        if pilot_examples or skip_examples:
            raise ValueError(
                "--train-question-ids no se puede combinar con "
                "--pilot-train-examples ni con --skip-train-examples."
            )
        return "train", select_by_ids(question_ids, train_data, test_data, seed)
    if skip_examples and not pilot_examples:
        raise ValueError("--skip-train-examples necesita --pilot-train-examples.")
    if pilot_examples:
        examples = sample_few_shot_examples(
            train_data, DEFAULT_FEW_SHOT_EXAMPLES, seed
        )
        solved = {item["question"] for item in examples}
        candidates = [item for item in train_data if item["question"] not in solved]
        if skip_examples:
            used = {
                item["question_id"]
                for item in select_pilot_examples(candidates, skip_examples)
            }
            candidates = [
                item for item in candidates if item["question_id"] not in used
            ]
        return "train", select_pilot_examples(candidates, pilot_examples)
    return "test", test_data


def check_no_prompt_overlap(
    evaluation_data: list[dict[str, Any]], system_prompt: str
) -> None:
    """Impide evaluar una pregunta que ya aparece resuelta en el prompt."""
    repeated = [
        item["question"] for item in evaluation_data
        if item["has_answer"] and item["question"] in system_prompt
    ]
    if repeated:
        raise ValueError(f"Preguntas evaluadas que están en el prompt: {repeated}")


def check_web_cache(evaluated_split: str, web_cache: Path | None) -> None:
    """Impide usar la caché en test, que debe simular la inferencia real."""
    if web_cache is not None and evaluated_split != "train":
        raise ValueError(
            "--web-cache solo se puede usar con preguntas de train "
            "(--pilot-train-examples o --train-question-ids). En test la búsqueda web es siempre en vivo."
        )


def describe_code_version() -> dict[str, Any]:
    """Devuelve el commit y si el código tenía cambios sin guardar en él.

    Sin git o fuera de un repositorio, los dos campos quedan en ``None``.
    """
    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        # results/ no cuenta: las salidas de otras ejecuciones no son código.
        changes = git("status", "--porcelain", "--", ".", ":(exclude)results")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": None, "git_uncommitted_changes": None}
    return {"git_commit": commit, "git_uncommitted_changes": bool(changes)}


def describe_model(
    model: Any, model_name: str, load_in_4bit: bool
) -> dict[str, Any]:
    """Devuelve la revisión descargada del modelo y su precisión de carga."""
    from huggingface_hub import try_to_load_from_cache

    # La caché guarda cada revisión en snapshots/<hash>/. Una ruta local no
    # tiene revisión y no se puede buscar en ella.
    config_path = (
        None if Path(model_name).exists()
        else try_to_load_from_cache(model_name, "config.json")
    )
    quantization = None
    if load_in_4bit:
        config = model.config.quantization_config
        quantization = {
            "method": "bitsandbytes 4-bit",
            "quant_type": config.bnb_4bit_quant_type,
            "double_quant": config.bnb_4bit_use_double_quant,
            "compute_dtype": str(config.bnb_4bit_compute_dtype),
        }
    return {
        "model_revision": (
            Path(config_path).parent.name if isinstance(config_path, str) else None
        ),
        "quantization": quantization,
    }


def choose_thinking_mode(adapter: str | None) -> bool | None:
    """Desactiva el razonamiento, salvo que se use un adaptador.

    Los adaptadores del proyecto se entrenaron con la plantilla por defecto, y
    cambiarla les daría una entrada distinta de la de su entrenamiento.
    """
    return None if adapter else False


def describe_generation(llm: HuggingFaceGenerator) -> dict[str, Any]:
    """Devuelve los ajustes de generación que dependen del modelo.

    ``repetition_penalty`` y ``suppress_tokens`` vienen del ``generation_config``
    del modelo y se aplican aunque no haya muestreo; ``None`` si no los define.
    """
    generation_config = getattr(llm.model, "generation_config", None)
    return {
        # None: el que traiga por defecto la plantilla de chat.
        "enable_thinking": llm.enable_thinking,
        "stop_token_ids": get_stop_token_ids(llm.tokenizer),
        "repetition_penalty": getattr(generation_config, "repetition_penalty", None),
        "suppress_tokens": getattr(generation_config, "suppress_tokens", None),
    }


def build_system_prompt(
    prompt_path: Path,
    prompt_mode: str,
    train_data: list[dict[str, Any]],
    n_examples: int,
    seed: int,
) -> str:
    template = prompt_path.read_text(encoding="utf-8").strip()
    if prompt_mode == "zero-shot":
        return template

    if n_examples <= 0:
        raise ValueError("--few-shot-examples debe ser mayor que cero.")
    examples = sample_few_shot_examples(train_data, n_examples, seed)
    if len(examples) < n_examples:
        raise ValueError(
            f"Se solicitaron {n_examples} ejemplos few-shot, pero solo hay "
            f"{len(examples)} ejemplos respondibles con contexto en train."
        )

    replacements: dict[str, str] = {}
    for index, example in enumerate(examples, start=1):
        replacements[f"example_{index}_context"] = example["context"]
        replacements[f"example_{index}_question"] = example["question"]
        replacements[f"example_{index}_answer"] = example["answer"]

    for key, value in replacements.items():
        template = template.replace("{" + key + "}", value)

    # The stock prompt has four example slots. Clear unused slots when the
    # caller requests fewer examples, rather than leaving raw placeholders.
    for index in range(n_examples + 1, 5):
        for field in ("context", "question", "answer"):
            template = template.replace(
                "{" + f"example_{index}_{field}" + "}", ""
            )

    unresolved = [
        f"example_{index}_{field}"
        for index in range(1, n_examples + 1)
        for field in ("context", "question", "answer")
        if "{" + f"example_{index}_{field}" + "}" in template
    ]
    if unresolved:
        raise ValueError(
            "El prompt no contiene placeholders suficientes para "
            f"{n_examples} ejemplos: {', '.join(unresolved)}"
        )
    return template


def build_retriever(
    retriever_name: str,
    index_path: Path,
    device: torch.device,
    web_cache: Path | None = None,
    cache_failures: bool = False,
) -> SingleContextRetriever:
    from src.training.finetuning import create_retriever

    aliases = {"legacy": "local", "current": "local_v2"}
    retriever = create_retriever(
        aliases.get(retriever_name, retriever_name), index_path, device
    )
    web_retriever = getattr(retriever, "web_retriever", None)
    if web_retriever is None:
        if web_cache is not None:
            raise ValueError(f"{retriever_name} no busca en la web: sobra --web-cache.")
        return SingleContextRetriever(retriever)
    web_search = WebSearchRecorder(web_retriever.search, web_cache, cache_failures)
    web_retriever.search = web_search
    return SingleContextRetriever(retriever, web_search)


class GoldContextRetriever:
    """Return the dataset-provided context for each question."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.contexts = {
            sample["question"]: sample.get("context") or ""
            for sample in samples
        }

    def retrieve(self, question: str) -> dict[str, Any]:
        context = self.contexts.get(question, "")
        return {
            "context": context,
            "context_id": "gold" if context else None,
            "score": None,
            "source": "gold" if context else "none",
        }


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
        ROOT / "prompts" / (
            "few_shot.md" if args.prompt_mode == "few-shot" else "primer.md"
        )
    )
    if not prompt_path.is_file():
        raise FileNotFoundError(f"No existe el prompt: {prompt_path}")
    system_prompt = build_system_prompt(
        prompt_path,
        args.prompt_mode,
        train_data,
        args.few_shot_examples,
        args.seed,
    )
    question_ids = read_question_ids(args.train_question_ids)
    evaluated_split, evaluation_data = select_evaluation_data(
        train_data, test_data, args.pilot_train_examples, args.seed,
        args.skip_train_examples, question_ids,
    )
    check_no_prompt_overlap(evaluation_data, system_prompt)
    check_web_cache(evaluated_split, args.web_cache)
    if args.cache_web_failures and args.web_cache is None:
        raise ValueError("--cache-web-failures necesita --web-cache.")
    check_output_dir(args.output_dir)
    code_version = describe_code_version()

    retriever = None
    if args.context_mode == "retrieved":
        retriever = build_retriever(
            args.retriever, args.context_index, device, args.web_cache,
            args.cache_web_failures,
        )
    elif args.context_mode == "original":
        retriever = SingleContextRetriever(
            GoldContextRetriever(train_data + test_data)
        )

    model, tokenizer = load_model(
        args.model, args.adapter, device, args.load_in_4bit
    )
    llm = HuggingFaceGenerator(
        model, tokenizer, device, args.max_length, args.max_new_tokens,
        choose_thinking_mode(args.adapter),
    )
    agent = SingleAgent(llm, retriever, system_prompt)

    config = vars(args).copy()
    config.update({
        "device": str(device),
        "test_examples": len(test_data),
        "train_examples": len(train_data),
        "evaluated_split": evaluated_split,
        "evaluated_examples": len(evaluation_data),
        "question_ids": question_ids,
        "web_cache_used": args.web_cache is not None,
        **describe_model(model, args.model, args.load_in_4bit),
        **describe_generation(llm),
        **code_version,
        "package_versions": describe_packages(),
        "resolved_prompt": str(prompt_path),
        "few_shot_examples_used": (
            args.few_shot_examples if args.prompt_mode == "few-shot" else 0
        ),
    })

    def answer_question(question: str) -> dict[str, Any]:
        result = agent.run(question)
        return {
            "prediction": result.answer,
            "context_mode": args.context_mode,
            "retriever": (
                args.retriever if args.context_mode == "retrieved"
                else args.context_mode
            ),
            "prompt_mode": args.prompt_mode,
            "retrieved_context_id": result.context_id,
            "retrieval_score": result.retrieval_score,
            "retrieval_source": result.retrieval_source,
        }

    run_evaluation(
        evaluation_data, answer_question, llm, retriever, args.output_dir, config
    )


if __name__ == "__main__":
    main()
