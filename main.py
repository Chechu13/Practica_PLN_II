"""Consola para preguntar a uno de los cuatro sistemas evaluados en la práctica.

Las librerías pesadas (torch, transformers) se importan dentro de las funciones
que las usan, para que el menú y ``--help`` respondan al momento.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "data" / "questions_train.json"
CONTEXTS = ROOT / "data" / "contexts.json"
INDEX = ROOT / "models" / "context_embeddings.pt"
TEST_SIZE = 0.2
SEED = 42
EXIT_WORD = "salir"


@dataclass(frozen=True)
class System:
    """Configuración de un sistema, igual que en su ``experiment_config.json``."""

    name: str
    description: str
    kind: str
    model: str
    retriever: str
    max_length: int
    max_new_tokens: int
    adapter: str | None = None


QWEN25 = "Qwen/Qwen2.5-7B-Instruct"
QWEN35 = "Qwen/Qwen3.5-9B"
QWEN35_ADAPTER = "models/finetuning/qwen35-9b-rag-local_v2"

SYSTEMS = {
    1: System(
        name="Agente único, Qwen2.5-7B",
        description="Recupera un contexto (local o web) y responde con 4 ejemplos.",
        kind="single_agent", model=QWEN25, retriever="fallback_v3",
        max_length=2048, max_new_tokens=320,
    ),
    2: System(
        name="Dos agentes, Qwen2.5-7B",
        description="El Extractor elige la evidencia y el Synthesizer responde.",
        kind="two_agents", model=QWEN25, retriever="fallback_v3",
        max_length=4096, max_new_tokens=320,
    ),
    3: System(
        name="Agente único, Qwen3.5-9B con QLoRA",
        description="Como el 1, con un modelo ajustado para esta tarea.",
        kind="single_agent", model=QWEN35, retriever="fallback_v3",
        max_length=2048, max_new_tokens=96, adapter=QWEN35_ADAPTER,
    ),
    4: System(
        name="Qwen3.5-9B con QLoRA, solo local",
        description="El mismo modelo ajustado, sin ejemplos y sin buscar en la web.",
        kind="finetuned", model=QWEN35, retriever="local_v2",
        max_length=512, max_new_tokens=96, adapter=QWEN35_ADAPTER,
    ),
}


@dataclass(frozen=True)
class Answer:
    """Respuesta de un sistema; un texto vacío significa que se abstiene."""

    text: str
    sources: list[str]
    web_failed: bool = False
    truncated: bool = False


Ask = Callable[[str], Answer]


class SetupError(RuntimeError):
    """Falta algo para poder cargar el sistema elegido."""


# --- Carga de los sistemas -------------------------------------------------


def check_requirements(system: System) -> None:
    """Comprueba lo necesario antes de cargar nada, de lo más rápido a lo más lento."""
    if not INDEX.is_file():
        raise SetupError(
            f"No existe el índice de contextos: {INDEX}\n"
            "Créalo con: uv run python scripts/create_context_embeddings.py"
        )
    if system.adapter:
        weights = ROOT / system.adapter / "adapter_model.safetensors"
        if not weights.is_file():
            raise SetupError(f"No existe el adaptador del modelo: {weights}")
    if system.kind == "two_agents" and importlib.util.find_spec("langgraph") is None:
        raise SetupError("Falta LangGraph. Instálalo con: uv sync --extra agentic")

    import torch

    if not torch.cuda.is_available():
        raise SetupError("Hace falta una GPU con CUDA: los modelos se cargan en 4 bits.")


def load_model_4bit(system: System, device: Any) -> tuple[Any, Any]:
    """Carga el modelo en 4 bits NF4, con su adaptador si lo tiene."""
    from scripts.experiments.infer_and_evaluate import load_model

    adapter = str(ROOT / system.adapter) if system.adapter else None
    return load_model(system.model, adapter, device, load_in_4bit=True)


def load_agent_parts(system: System, device: Any) -> tuple[Any, Any, list[dict]]:
    """Carga lo común a los sistemas con agentes: recuperador, modelo y train."""
    from scripts.agents.run_single_agent import (
        HuggingFaceGenerator,
        build_retriever,
        choose_thinking_mode,
        load_splits,
    )

    # Los ejemplos del prompt salen de train; la parte de test no se usa.
    train_data, _ = load_splits(QUESTIONS, CONTEXTS, TEST_SIZE, SEED)
    retriever = build_retriever(system.retriever, INDEX, device)
    model, tokenizer = load_model_4bit(system, device)
    llm = HuggingFaceGenerator(
        model, tokenizer, device, system.max_length, system.max_new_tokens,
        choose_thinking_mode(system.adapter),
    )
    return llm, retriever, train_data


def start_question(llm: Any, retriever: Any) -> None:
    """Vacía los registros de la pregunta anterior."""
    llm.reset_usage()
    retriever.reset_usage()
    # Tras 10 búsquedas fallidas seguidas el registro anula la ejecución. Sirve al
    # evaluar, pero aquí bloquearía la consola hasta reiniciarla.
    retriever.web_search.consecutive_failures = 0


def build_answer(text: str, sources: list[str], llm: Any, retriever: Any) -> Answer:
    """Une la respuesta de un agente con los problemas anotados en la pregunta."""
    return Answer(
        text,
        sources,
        web_failed=retriever.usage()["web_failed_searches"] > 0,
        truncated=llm.usage()["truncated_calls"] > 0,
    )


def describe_source(source: str | None, context_id: str | None) -> str:
    """Escribe el origen de un contexto; en la web, su identificador es la URL."""
    if source == "web":
        return f"web ({context_id})"
    return f"local (contexto {context_id})"


def load_single_agent(system: System, device: Any) -> Ask:
    """Opciones 1 y 3: un agente que recupera un contexto y responde."""
    from scripts.agents.run_single_agent import (
        DEFAULT_FEW_SHOT_EXAMPLES,
        build_system_prompt,
    )
    from src.agents.single_agent import SingleAgent

    llm, retriever, train_data = load_agent_parts(system, device)
    prompt = build_system_prompt(
        ROOT / "prompts" / "few_shot.md", "few-shot", train_data,
        DEFAULT_FEW_SHOT_EXAMPLES, SEED,
    )
    agent = SingleAgent(llm, retriever, prompt)

    def ask(question: str) -> Answer:
        start_question(llm, retriever)
        result = agent.run(question)
        sources = (
            [describe_source(result.retrieval_source, result.context_id)]
            if result.context else []
        )
        return build_answer(result.answer, sources, llm, retriever)

    return ask


def load_two_agents(system: System, device: Any) -> Ask:
    """Opción 2: Extractor y Synthesizer, sin Planner ni Validator."""
    from scripts.agents.run_multi_agent import build_short_synthesizer_prompt
    from src.agents.multi_agent import MultiAgentPipeline

    llm, retriever, train_data = load_agent_parts(system, device)
    pipeline = MultiAgentPipeline(
        llm,
        retriever,
        max_extractor_queries=2,
        synthesizer_prompt=build_short_synthesizer_prompt(train_data, SEED),
        skip_planner=True,
        skip_validator=True,
    )

    def ask(question: str) -> Answer:
        start_question(llm, retriever)
        result = pipeline.run(question)
        sources = [
            describe_source(item["source"], item["context_id"])
            for item in result["evidence"]
        ]
        return build_answer(result["answer"], sources, llm, retriever)

    return ask


def load_finetuned(system: System, device: Any) -> Ask:
    """Opción 4: el modelo ajustado, con el prompt y el recorte de su entrenamiento."""
    from src.training.finetuning import (
        apply_context_source,
        build_system_prompt,
        create_retriever,
        evaluate_model,
    )

    retriever = create_retriever(system.retriever, INDEX, device)
    model, tokenizer = load_model_4bit(system, device)
    prompt = build_system_prompt("controlled", "zero", [], tokenizer, 0)
    # Como en finetuning.py: los 512 tokens incluyen la respuesta y la marca de fin.
    max_input_tokens = system.max_length - system.max_new_tokens - 1

    def ask(question: str) -> Answer:
        samples = apply_context_source(
            [{"question": question}], system.retriever, retriever
        )
        if "retrieval_error" in samples[0]:
            raise RuntimeError(samples[0]["retrieval_error"])
        row = evaluate_model(
            model, tokenizer, samples, prompt, max_input_tokens,
            system.max_new_tokens, device,
        )[0]
        sources = (
            [describe_source("local", row["retrieved_context_id"])]
            if samples[0]["context"] else []
        )
        return Answer(row["prediction"], sources)

    return ask


LOADERS = {
    "single_agent": load_single_agent,
    "two_agents": load_two_agents,
    "finetuned": load_finetuned,
}


def load_system(system: System) -> Ask:
    """Carga el sistema elegido y devuelve la función que responde preguntas."""
    check_requirements(system)
    import torch

    try:
        return LOADERS[system.kind](system, torch.device("cuda"))
    except torch.cuda.OutOfMemoryError as error:
        raise SetupError(
            "No hay memoria suficiente en la GPU. Cierra otros programas que la "
            "usen y vuelve a intentarlo."
        ) from error
    except Exception as error:
        raise SetupError(
            f"No se pudo cargar el sistema: {type(error).__name__}: {error}"
        ) from error


# --- Consola ---------------------------------------------------------------


def choose_system() -> int | None:
    """Muestra el menú hasta recibir una opción válida; ``None`` es salir."""
    print("Sistemas disponibles:\n")
    for number, system in SYSTEMS.items():
        print(f"  {number}. {system.name}\n     {system.description}")
    while True:
        choice = input(f"\nElige un sistema (1-{len(SYSTEMS)}) o '{EXIT_WORD}': ")
        choice = choice.strip().lower()
        if choice == EXIT_WORD:
            return None
        if choice in {str(number) for number in SYSTEMS}:
            return int(choice)
        print(f"Opción no válida. Escribe un número del 1 al {len(SYSTEMS)}.")


def show_answer(answer: Answer, seconds: float) -> None:
    """Muestra la respuesta, o por qué no la hay, con su fuente y su tiempo."""
    answered = bool(answer.text.strip())
    if answered:
        print(f"Respuesta: {answer.text}")
    elif answer.web_failed:
        print(
            "Sin respuesta: alguna búsqueda web falló o no devolvió resultados, así "
            "que puede que sí exista."
        )
    elif answer.sources:
        print(
            "El sistema se abstiene: no da una respuesta con la evidencia disponible."
        )
    else:
        # Puede no haber buscado: fallback_v3 descarta, por ejemplo, los saludos.
        print("El sistema se abstiene: no tiene un contexto en el que basarse.")
    label = "Fuente" if answered or not answer.sources else "Fuente consultada"
    print(f"{label}: {'; '.join(answer.sources) or 'ninguna'}")
    if answered and answer.web_failed:
        print("Aviso: alguna búsqueda web falló o no devolvió resultados.")
    if answer.truncated:
        print(
            "Aviso: la entrada no cabía en el límite del modelo y se recortó; el "
            "resultado puede no ser fiable."
        )
    print(f"Tiempo: {seconds:.2f} s")


def answer_question(ask: Ask, question: str) -> bool:
    """Responde una pregunta; si falla, lo explica y devuelve ``False``."""
    started = time.perf_counter()
    try:
        # Los recuperadores escriben su traza de depuración: aquí no interesa.
        with contextlib.redirect_stdout(io.StringIO()):
            answer = ask(question)
    except Exception as error:
        print(f"No se pudo responder: {type(error).__name__}: {error}")
        return False
    show_answer(answer, time.perf_counter() - started)
    return True


def question_loop(ask: Ask) -> None:
    print(f"\nEscribe preguntas en inglés, o '{EXIT_WORD}' para terminar.")
    while True:
        question = input("\nPregunta: ").strip()
        if question.lower() == EXIT_WORD:
            return
        if question:
            answer_question(ask, question)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    options = "\n".join(f"  {n}. {system.name}" for n, system in SYSTEMS.items())
    parser = argparse.ArgumentParser(
        description="Responde preguntas en inglés con uno de los sistemas evaluados.",
        epilog=f"sistemas:\n{options}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--system", type=int, choices=tuple(SYSTEMS),
        help="Número del sistema. Sin esta opción se muestra el menú.",
    )
    parser.add_argument(
        "--question", help="Responde solo esta pregunta y termina (con --system)."
    )
    args = parser.parse_args(argv)
    if args.question is not None:
        if args.system is None:
            parser.error("--question necesita --system.")
        if not args.question.strip():
            parser.error("--question no puede estar vacía.")
    return args


def run(args: argparse.Namespace) -> int:
    """Ejecuta el programa y devuelve su código de salida."""
    number = args.system or choose_system()
    if number is None:
        return 0
    system = SYSTEMS[number]
    print(f"\nCargando: {system.name}. Puede tardar unos minutos...", flush=True)
    try:
        ask = load_system(system)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if args.question is not None:
        return 0 if answer_question(ask, args.question.strip()) else 1
    question_loop(ask)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Una consola de Windows sin UTF-8 mostrará "?" en vez de dar un error.
        stream.reconfigure(errors="replace")
    args = parse_args(argv)
    try:
        return run(args)
    except (KeyboardInterrupt, EOFError):
        print("\nPrograma terminado.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
