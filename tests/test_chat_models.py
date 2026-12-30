"""Pruebas de la plantilla de chat y los tokens de parada de cada modelo.

Las que usan un tokenizador real lo leen de la caché de Hugging Face y se
saltan si no está descargado.
"""
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from scripts.agents.run_single_agent import (
    HuggingFaceGenerator,
    choose_thinking_mode,
    describe_generation,
)
from scripts.experiments.infer_and_evaluate import (
    build_input_text,
    generate_prediction,
    get_stop_token_ids,
    remove_reasoning,
)

QWEN25 = "Qwen/Qwen2.5-7B-Instruct"
QWEN35 = "Qwen/Qwen3.5-9B"
GEMMA_12B = "google/gemma-4-12B-it"
GEMMA_E4B = "google/gemma-4-E4B-it"


def load_tokenizer(name):
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} no está en la caché local.")


def build(tokenizer, enable_thinking):
    return build_input_text("Q?", "Text.", "System.", tokenizer, False, enable_thinking)


def test_qwen25_input_and_stop_token_do_not_change():
    tokenizer = load_tokenizer(QWEN25)
    # Texto escrito a mano: es la entrada que recibía antes de este cambio.
    expected = (
        "<|im_start|>system\nSystem.<|im_end|>\n"
        "<|im_start|>user\nContext:\nText.\n\nQuestion: Q?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    assert build(tokenizer, None) == build(tokenizer, False) == expected
    assert get_stop_token_ids(tokenizer) == [151645] == [tokenizer.eos_token_id]


def test_qwen35_closes_its_reasoning_only_when_it_is_disabled():
    tokenizer = load_tokenizer(QWEN35)

    assert build(tokenizer, None).endswith("<think>\n")
    assert build(tokenizer, False).endswith("<think>\n\n</think>\n\n")
    assert tokenizer.convert_ids_to_tokens(get_stop_token_ids(tokenizer)) == ["<|im_end|>"]


@pytest.mark.parametrize("name", [GEMMA_12B, GEMMA_E4B])
def test_gemma_stops_at_the_end_of_the_turn_and_gets_the_system_prompt(name):
    tokenizer = load_tokenizer(name)
    text = build(tokenizer, False)

    assert text.startswith("<bos><|turn>system\nSystem.<turn|>")
    assert "<|think|>" not in text
    # La plantilla ya escribe <bos>: al tokenizar no se debe añadir otro.
    assert tokenizer(text)["input_ids"].count(tokenizer.bos_token_id) == 1
    assert tokenizer.convert_ids_to_tokens(get_stop_token_ids(tokenizer)) == [
        "<eos>", "<turn|>"
    ]


@pytest.mark.parametrize(("raw", "expected"), [
    # Salida real de Gemma 4 12B: la plantilla ya había abierto el bloque.
    ("thought\n<channel|>Paris<turn|>", "Paris"),
    ("<|channel>thought\n<channel|>Paris<turn|>", "Paris"),
    ("<|channel>thought\nLong text.<channel|>Paris", "Paris"),
    ("Paris<turn|>", "Paris"),
    ('thought\n<channel|>{"steps": []}<turn|>', '{"steps": []}'),
    # Una respuesta escrita antes del cierre no se pierde.
    ("Paris<channel|><turn|>", "Paris"),
    ("Paris<|channel>thought\nok<channel|>", "Paris"),
    # Sin cerrar: el texto se conserva para que el corte sea visible.
    ("<|channel>thought\nLong text", "thought\nLong text"),
])
def test_gemma_reasoning_block_is_removed_from_the_answer(raw, expected):
    tokenizer = load_tokenizer(GEMMA_12B)
    token_ids = tokenizer(raw, add_special_tokens=False)["input_ids"]

    answer_ids = remove_reasoning(token_ids, tokenizer)

    assert tokenizer.decode(answer_ids, skip_special_tokens=True) == expected


@pytest.mark.parametrize("name", [QWEN25, QWEN35])
def test_qwen_answers_are_not_modified(name):
    tokenizer = load_tokenizer(name)
    token_ids = tokenizer("thought\nParis <|channel> x<|im_end|>")["input_ids"]

    assert remove_reasoning(token_ids, tokenizer) == token_ids


class FakeTokenizer:
    """Tokenizador con una marca de fin de turno distinta de la de fin de texto."""

    pad_token_id = 0
    eos_token_id = 1
    eot_token_id = 106
    chat_template = None

    def __call__(self, prompt, **kwargs):
        return {"input_ids": torch.tensor([[5, 6]])}

    def batch_decode(self, token_ids, **kwargs):
        return ["answer"]


class FakeModel:
    config = SimpleNamespace(is_encoder_decoder=False)

    def __init__(self, last_token):
        self.last_token = last_token

    def generate(self, input_ids, **kwargs):
        self.options = kwargs
        return torch.cat((input_ids, torch.tensor([[7, self.last_token]])), dim=1)


@pytest.mark.parametrize(("last_token", "cut"), [(1, False), (106, False), (8, True)])
def test_the_end_of_turn_stops_generation_and_is_not_a_cut(last_token, cut):
    model, usage = FakeModel(last_token), {}

    generate_prediction(
        model, FakeTokenizer(), "q", "c", "p", torch.device("cpu"), 16, 2, usage
    )

    assert model.options["eos_token_id"] == [1, 106]
    assert usage["hit_token_limit"] is cut


def test_reasoning_is_disabled_and_saved_unless_there_is_an_adapter():
    def describe(adapter):
        return describe_generation(HuggingFaceGenerator(
            None, FakeTokenizer(), torch.device("cpu"), 16, 2,
            choose_thinking_mode(adapter),
        ))

    assert describe(None) == {
        "enable_thinking": False, "stop_token_ids": [1, 106],
        "repetition_penalty": None, "suppress_tokens": None,
    }
    assert describe("adapter")["enable_thinking"] is None


def test_the_generator_passes_its_reasoning_mode_to_the_template():
    received = {}

    class ChatTokenizer(FakeTokenizer):
        chat_template = "template"

        def apply_chat_template(self, messages, **options):
            received.update(options)
            return "prompt"

    llm = HuggingFaceGenerator(
        FakeModel(1), ChatTokenizer(), torch.device("cpu"), 16, 2, False
    )
    llm.generate("q", "c", "p")

    assert received["enable_thinking"] is False


def test_generation_settings_of_the_model_are_saved():
    model = FakeModel(1)
    model.generation_config = SimpleNamespace(
        repetition_penalty=1.05, suppress_tokens=[9]
    )
    saved = describe_generation(
        HuggingFaceGenerator(model, FakeTokenizer(), torch.device("cpu"), 16, 2)
    )

    assert (saved["repetition_penalty"], saved["suppress_tokens"]) == (1.05, [9])


@pytest.mark.parametrize(("raw", "removed"), [
    ("thought\n<channel|>Paris<turn|>", 3), ("Paris<turn|>", 0),
])
def test_the_untrimmed_output_is_saved_only_when_something_is_removed(raw, removed):
    tokenizer, usage = load_tokenizer(GEMMA_12B), {}
    output = tokenizer(raw, add_special_tokens=False, return_tensors="pt")["input_ids"]

    class Model:
        config = SimpleNamespace(is_encoder_decoder=False)

        def generate(self, input_ids, **kwargs):
            return torch.cat((input_ids, output), dim=1)

    answer, _, _ = generate_prediction(
        Model(), tokenizer, "q", "c", "p", torch.device("cpu"), 64, 8, usage
    )

    assert (answer, usage["reasoning_tokens"]) == ("Paris", removed)
    assert usage.get("untrimmed_output") == (raw if removed else None)
