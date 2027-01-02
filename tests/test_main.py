"""Prueba la consola de main.py sin GPU, red ni modelos."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import main

RESULTS = main.ROOT / "results"
REFERENCES = {
    1: RESULTS / "agents" / "test_single_agent_4bit",
    2: RESULTS / "agents" / "test_multi_agent_4bit_2agents",
    3: RESULTS / "agents" / "qwen35-9b-rag-local_v2-agent-fallback_v3",
    4: RESULTS / "finetuning" / "qwen35-9b-rag-local_v2",
}


def read_reference(number):
    path = REFERENCES[number] / "experiment_config.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def type_lines(monkeypatch):
    """Simula lo que se escribe; al acabarse las líneas, hay fin de entrada."""
    def set_lines(*lines):
        pending = iter(lines)

        def fake_input(prompt=""):
            line = next(pending, EOFError())
            if isinstance(line, BaseException):
                raise line
            return line

        monkeypatch.setattr("builtins.input", fake_input)

    return set_lines


@pytest.fixture
def loaded(monkeypatch):
    """Sustituye la carga por un sistema falso y anota cuáles se cargan."""
    systems = []

    def ask(question):
        if question == "fail":
            raise RuntimeError("fallo simulado")
        if question == "unknown":
            return main.Answer("", [])
        print("traza del recuperador")
        return main.Answer(f"answer to {question}", ["local (contexto c1)"])

    def load_system(system):
        systems.append(system)
        return ask

    monkeypatch.setattr(main, "load_system", load_system)
    return systems


# --- Consola ---------------------------------------------------------------


def test_menu_rejects_invalid_input_and_loads_only_the_chosen_system(
    type_lines, loaded, capsys
):
    type_lines("", "abc", "0", "5", " 2 ", "salir")

    assert main.main([]) == 0
    output = capsys.readouterr().out
    assert output.count("Opción no válida") == 4
    assert all(system.name in output for system in main.SYSTEMS.values())
    assert loaded == [main.SYSTEMS[2]]


def test_menu_can_be_left_without_loading_anything(type_lines, loaded):
    type_lines("salir")

    assert main.main([]) == 0
    assert loaded == []


def test_question_is_answered_without_menu_or_loop(type_lines, loaded, capsys):
    type_lines()

    assert main.main(["--system", "3", "--question", "who?"]) == 0
    output = capsys.readouterr().out
    assert "Respuesta: answer to who?" in output
    assert "Fuente: local (contexto c1)" in output
    assert "Tiempo: " in output
    assert "traza del recuperador" not in output
    assert "Programa terminado" not in output
    assert loaded == [main.SYSTEMS[3]]


def test_loop_survives_errors_and_ignores_empty_lines(type_lines, loaded, capsys):
    type_lines("fail", "", "   ", "unknown", "who?", "SALIR")

    assert main.main(["--system", "1"]) == 0
    output = capsys.readouterr().out
    assert "No se pudo responder: RuntimeError: fallo simulado" in output
    assert "El sistema se abstiene" in output
    assert "Fuente: ninguna" in output
    assert output.count("Tiempo: ") == 2


@pytest.mark.parametrize("end", [KeyboardInterrupt(), EOFError()])
def test_interruption_ends_without_traceback(type_lines, loaded, capsys, end):
    type_lines("who?", end)

    assert main.main(["--system", "1"]) == 0
    assert "Programa terminado" in capsys.readouterr().out


def test_failed_single_question_returns_an_error_code(loaded):
    assert main.main(["--system", "1", "--question", "fail"]) == 1


@pytest.mark.parametrize("options", [
    ["--question", "who?"], ["--system", "1", "--question", " "], ["--system", "5"],
])
def test_invalid_options_are_rejected(loaded, options):
    with pytest.raises(SystemExit) as error:
        main.main(options)
    assert error.value.code == 2
    assert loaded == []


def show(capsys, *args, **kwargs):
    main.show_answer(main.Answer(*args, **kwargs), 1.234)
    return capsys.readouterr().out


def test_failed_web_search_is_not_shown_as_an_abstention(capsys):
    output = show(capsys, "", ["local (contexto c1)"], web_failed=True)

    assert "Sin respuesta: alguna búsqueda web falló" in output
    assert "se abstiene" not in output
    assert "Aviso" not in output
    assert "1.23 s" in output


def test_failed_web_search_is_a_warning_if_there_is_an_answer(capsys):
    output = show(capsys, "answer", ["local (contexto c1)"], web_failed=True)

    assert "Respuesta: answer" in output
    assert "Aviso: alguna búsqueda web falló" in output
    assert "Sin respuesta" not in output


def test_abstention_message_depends_on_having_a_source(capsys):
    with_source = show(capsys, "", ["local (contexto c1)"])
    without_source = show(capsys, "", [])

    assert "con la evidencia disponible" in with_source
    assert "Fuente consultada: local (contexto c1)" in with_source
    assert "no tiene un contexto" in without_source
    assert "evidencia" not in without_source
    assert "consultada" not in without_source


@pytest.mark.parametrize("text", ["answer", ""])
def test_truncated_input_is_reported(capsys, text):
    assert "se recortó" in show(capsys, text, [], truncated=True)
    assert "se recortó" not in show(capsys, text, [])


def test_help_does_not_import_heavy_libraries():
    code = (
        "import sys, main\n"
        "try: main.main(['--help'])\n"
        "except SystemExit: pass\n"
        "assert not {'torch', 'transformers'} & set(sys.modules)"
    )
    subprocess.run(
        [sys.executable, "-c", code], cwd=main.ROOT, check=True, capture_output=True
    )


# --- Requisitos ------------------------------------------------------------


@pytest.fixture
def cuda(monkeypatch):
    """Permite simular si hay GPU; por defecto, sí."""
    import torch

    def set_available(available):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)

    set_available(True)
    return set_available


@pytest.fixture
def files(monkeypatch, tmp_path):
    """Crea un índice y un adaptador vacíos en una carpeta temporal."""
    index = tmp_path / "index.pt"
    index.touch()
    weights = tmp_path / main.QWEN35_ADAPTER / "adapter_model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.touch()
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "INDEX", index)
    return SimpleNamespace(index=index, weights=weights)


def expect_setup_error(capsys, text):
    assert main.main(["--system", "3"]) == 1
    error = capsys.readouterr().err
    assert text in error
    assert "Traceback" not in error


def test_missing_index(cuda, files, capsys):
    files.index.unlink()
    expect_setup_error(capsys, "No existe el índice")


def test_missing_adapter(cuda, files, capsys):
    files.weights.unlink()
    expect_setup_error(capsys, "No existe el adaptador")


def test_missing_cuda(cuda, files, capsys):
    cuda(False)
    expect_setup_error(capsys, "CUDA")


def test_loading_errors_are_explained(cuda, files, monkeypatch, capsys):
    import torch

    def fail(error):
        def load(system, device):
            raise error
        monkeypatch.setitem(main.LOADERS, "single_agent", load)

    fail(torch.cuda.OutOfMemoryError())
    expect_setup_error(capsys, "No hay memoria suficiente")
    fail(OSError("modelo no descargado"))
    expect_setup_error(capsys, "OSError: modelo no descargado")


# --- Configuración de cada sistema -----------------------------------------


class FakeRetriever:
    """Recuperador que siempre encuentra el mismo contexto web."""

    def __init__(self):
        self.web_search = SimpleNamespace(consecutive_failures=10)
        self.failed = 0

    def reset_usage(self):
        pass

    def usage(self):
        return {"web_failed_searches": self.failed}

    def retrieve(self, question, n_passages=1):
        # El recuperador real falla si llega a 10 búsquedas fallidas seguidas.
        assert self.web_search.consecutive_failures == 0
        return {
            "context": "text", "context_id": "https://example.org",
            "score": 1.0, "source": "web",
        }


@pytest.fixture
def received(cuda, files, monkeypatch):
    """Sustituye modelo y recuperador, y anota con qué se cargan y se llaman."""
    from scripts.agents import run_single_agent
    from scripts.experiments import infer_and_evaluate
    from src.training import finetuning

    # Prompts, datos y few-shot reales: solo el índice y el adaptador son falsos.
    monkeypatch.setattr(main, "ROOT", RESULTS.parent)
    values = {
        "calls": [], "retriever": FakeRetriever(), "truncated": False,
        "coverage": "sufficient",
    }

    def load_model(model, adapter, device, load_in_4bit=False):
        values.update(model=model, adapter=adapter, load_in_4bit=load_in_4bit)
        return SimpleNamespace(), SimpleNamespace()

    def build_retriever(name, index, device):
        values["retriever_name"] = name
        return values["retriever"]

    def generate(model, tokenizer, question, context, prompt, device,
                 max_length, max_new_tokens, usage, enable_thinking):
        values["calls"].append(prompt)
        values.update(
            max_length=max_length, max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
        )
        usage.update(
            input_tokens=1, output_tokens=1, hit_token_limit=False,
            truncated=values["truncated"],
        )
        answer = "answer"
        if "Extractor agent" in prompt:
            answer = json.dumps({
                "coverage": values["coverage"], "relevant_ids": ["C1"],
                "next_query": f"query {len(values['calls'])}",
            })
        return answer, 0.0, 1

    def create_retriever(name, index, device):
        values["retriever_name"] = name
        return SimpleNamespace(retrieve=values["local_result"])

    def evaluate_model(model, tokenizer, samples, prompt, max_input, max_new, device):
        values.update(max_input=max_input, max_new_tokens=max_new)
        values["calls"].append(prompt)
        return [{
            "prediction": "answer", "retrieved_context_id": samples[0]["context_id"],
        }]

    values["local_result"] = lambda question: {
        "context": "text", "context_id": "c1", "source": "c1",
    }
    monkeypatch.setattr(infer_and_evaluate, "load_model", load_model)
    monkeypatch.setattr(run_single_agent, "build_retriever", build_retriever)
    monkeypatch.setattr(run_single_agent, "generate_prediction", generate)
    monkeypatch.setattr(finetuning, "create_retriever", create_retriever)
    monkeypatch.setattr(finetuning, "evaluate_model", evaluate_model)
    return values


def check_model(received, number):
    """Comprueba el modelo y el límite de salida frente al experimento."""
    reference = read_reference(number)
    adapter = main.SYSTEMS[number].adapter
    assert received["model"] == reference.get("model", reference.get("model_id"))
    assert received["adapter"] == (str(main.ROOT / adapter) if adapter else None)
    assert received["load_in_4bit"] is True
    assert received["max_new_tokens"] == reference["max_new_tokens"]
    return reference


@pytest.mark.parametrize("number, thinking", [(1, False), (3, None)])
def test_single_agent_matches_its_experiment(received, number, thinking):
    from scripts.agents.run_single_agent import load_splits, sample_few_shot_examples

    answer = main.load_system(main.SYSTEMS[number])("who?")

    reference = check_model(received, number)
    assert main.SYSTEMS[number].adapter == reference["adapter"]
    assert received["retriever_name"] == reference["retriever"]
    assert received["max_length"] == reference["max_length"]
    assert received["enable_thinking"] is thinking
    assert (main.TEST_SIZE, main.SEED) == (reference["test_size"], reference["seed"])
    assert answer == main.Answer("answer", ["web (https://example.org)"])

    train, test = load_splits(main.QUESTIONS, main.CONTEXTS, main.TEST_SIZE, main.SEED)
    [prompt] = received["calls"]
    examples = sample_few_shot_examples(train, reference["few_shot_examples"], 42)
    assert all(item["question"] in prompt for item in examples)
    assert not any(item["question"] in prompt for item in test if item["has_answer"])


def test_two_agents_match_their_experiment(received):
    pytest.importorskip("langgraph")

    answer = main.load_system(main.SYSTEMS[2])("who?")

    reference = check_model(received, 2)
    assert received["retriever_name"] == reference["retriever"]
    assert received["max_length"] == reference["max_length"]
    assert received["enable_thinking"] is reference["enable_thinking"] is False
    # Solo llaman al modelo el Extractor y el Synthesizer, con el prompt evaluado.
    extractor_prompt, synthesizer_prompt = received["calls"]
    assert "Extractor agent" in extractor_prompt
    assert synthesizer_prompt == reference["synthesizer_prompt"]
    assert answer == main.Answer("answer", ["web (https://example.org)"])


def test_extractor_stops_at_the_evaluated_number_of_queries(received):
    pytest.importorskip("langgraph")
    received["coverage"] = "insufficient"

    main.load_system(main.SYSTEMS[2])("who?")

    extractor_calls = [p for p in received["calls"] if "Extractor agent" in p]
    assert len(extractor_calls) == read_reference(2)["max_extractor_queries"] == 2


def test_finetuned_model_matches_its_experiment(received):
    answer = main.load_system(main.SYSTEMS[4])("who?")

    reference = check_model(received, 4)
    assert main.SYSTEMS[4].adapter.endswith(reference["run_name"])
    assert received["retriever_name"] == reference["context_source"]
    assert main.SYSTEMS[4].max_length == reference["max_seq_length"]
    assert received["max_input"] == 512 - 96 - 1
    prompt = (REFERENCES[4] / "system_prompt.txt").read_text(encoding="utf-8")
    assert received["calls"] == [prompt]
    assert answer == main.Answer("answer", ["local (contexto c1)"])


def test_finetuned_retrieval_error_is_not_an_abstention(received):
    def fail(question):
        raise RuntimeError("fallo del índice")

    received["local_result"] = fail
    ask = main.load_system(main.SYSTEMS[4])

    with pytest.raises(RuntimeError, match="fallo del índice"):
        ask("who?")


@pytest.mark.parametrize("number", [1, 2, 3])
def test_agents_report_failed_searches_and_truncated_inputs(received, number):
    if number == 2:
        pytest.importorskip("langgraph")
    ask = main.load_system(main.SYSTEMS[number])

    received["retriever"].failed = 1
    received["truncated"] = True
    answer = ask("who?")
    assert (answer.web_failed, answer.truncated) == (True, True)

    received["retriever"].failed = 0
    received["truncated"] = False
    answer = ask("who?")
    assert (answer.web_failed, answer.truncated) == (False, False)
