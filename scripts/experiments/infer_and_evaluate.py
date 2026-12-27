"""Ejecuta y evalúa un modelo de generación de texto de Hugging Face
en la partición de prueba.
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate_predictions  # noqa: E402
from src.preprocess.preprocess import prepare_dataset  # noqa: E402
from src.retrieval.context_retriever import ContextRetriever  # noqa: E402
from src.retrieval.v3.fallback_retriever import FallbackRetriever

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PROMPT = ROOT / "prompts" / "primer.md"
DEFAULT_INDEX = ROOT / "models" / "context_embeddings.pt"
DEFAULT_OUTPUT = ROOT / "results" / "experiments" / "inference"


def load_test_data(
    questions_path: Path,
    contexts_path: Path,
    test_size: float,
    seed: int,
) -> list[dict[str, Any]]:
    dataset = prepare_dataset(str(questions_path), str(contexts_path))
    _, test_data = train_test_split(
        dataset,
        test_size=test_size,
        random_state=seed,
    )
    return test_data


def build_4bit_config(device: torch.device) -> Any:
    """Misma cuantización NF4 que usan los scripts de QLoRA del proyecto."""
    from transformers import BitsAndBytesConfig

    if device.type != "cuda":
        raise ValueError("La carga en 4 bits requiere CUDA.")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=(
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ),
    )


def load_model(
    model_name: str,
    adapter_path: str | None,
    device: torch.device,
    load_in_4bit: bool = False,
) -> tuple[Any, Any]:
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
    )

    config = AutoConfig.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "El tokenizador no define pad_token_id ni eos_token_id."
            )
        tokenizer.pad_token = tokenizer.eos_token

    model_class = (
        AutoModelForSeq2SeqLM
        if config.is_encoder_decoder
        else AutoModelForCausalLM
    )
    if load_in_4bit:
        quantization = build_4bit_config(device)
        model = model_class.from_pretrained(
            model_name,
            quantization_config=quantization,
            torch_dtype=quantization.bnb_4bit_compute_dtype,
            device_map={"": device.index or 0},
        )
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = model_class.from_pretrained(model_name, torch_dtype=dtype)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    # En 4 bits, device_map ya ha colocado el modelo en la GPU.
    if not load_in_4bit:
        model.to(device)
    model.eval()
    return model, tokenizer


def build_input_text(
    question: str,
    context: str,
    system_prompt: str,
    tokenizer: Any,
    is_encoder_decoder: bool,
    enable_thinking: bool | None = None,
) -> str:
    """Escribe la entrada con la plantilla de chat del modelo, si tiene.

    Con ``enable_thinking=False`` se pide a la plantilla que no abra el modo de
    razonamiento; las que no lo tienen, como la de Qwen2.5, ignoran la opción.
    Con ``None`` se deja el comportamiento por defecto de la plantilla.
    """
    user_content = (
        f"Context:\n{context or 'No context is available.'}\n\n"
        f"Question: {question}"
    )
    if (
        not is_encoder_decoder
        and getattr(tokenizer, "chat_template", None)
        and hasattr(tokenizer, "apply_chat_template")
    ):
        options = (
            {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        )
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            tokenize=False,
            add_generation_prompt=True,
            **options,
        )
    return f"{system_prompt}\n\n{user_content}\n\nAnswer:"


def get_stop_token_ids(tokenizer: Any) -> list[int]:
    """Devuelve los tokens que terminan la respuesta, según el tokenizador.

    En Qwen, ``eos_token`` ya es la marca que cierra el turno. Gemma 4 cierra el
    turno con otra, que declara aparte como ``eot_token``.
    """
    candidates = [
        getattr(tokenizer, name, None) for name in ("eos_token_id", "eot_token_id")
    ]
    return [token_id for token_id in candidates if token_id is not None]


def remove_reasoning(token_ids: list[int], tokenizer: Any) -> list[int]:
    """Quita los bloques de razonamiento cerrados y conserva el resto.

    Solo actúa si el tokenizador declara ``eoc_token``, la marca que cierra el
    razonamiento: es el caso de Gemma 4, no el de Qwen. Un bloque empieza en su
    marca de apertura. También cuenta si la salida empieza por ``thought``,
    porque Gemma a veces repite solo el final del bloque que ya le abrió la
    plantilla. Con un cierre suelto se quita solo la marca, para no perder una
    respuesta escrita antes. Un bloque sin cerrar se deja, para que se vea.
    """
    start = getattr(tokenizer, "soc_token_id", None)
    end = getattr(tokenizer, "eoc_token_id", None)
    while end is not None and end in token_ids:
        close = token_ids.index(end)
        before = token_ids[:close]
        if tokenizer.decode(before).startswith("thought\n"):
            first = 0
        elif start in before:
            first = before.index(start)
        else:
            first = close
        token_ids = token_ids[:first] + token_ids[close + 1:]
    return token_ids


def generate_prediction(
    model: Any,
    tokenizer: Any,
    question: str,
    context: str,
    system_prompt: str,
    device: torch.device,
    max_length: int,
    max_new_tokens: int,
    token_usage: dict[str, Any] | None = None,
    enable_thinking: bool | None = None,
) -> tuple[str, float, int]:
    """Genera una respuesta y devuelve texto, segundos y tokens generados.

    Si se pasa ``token_usage``, se rellena con los tokens de entrada (los que
    recibe el modelo, después de truncar) y los de salida, y se indica si el
    prompt no cabía, si la respuesta se cortó por ``max_new_tokens`` y cuántos
    de los tokens de salida eran de razonamiento y se han quitado del texto. Si
    se ha quitado alguno, se guarda también el texto sin recortar.
    """
    is_encoder_decoder = bool(model.config.is_encoder_decoder)
    prompt = build_input_text(
        question, context, system_prompt, tokenizer, is_encoder_decoder,
        enable_thinking,
    )
    stop_token_ids = get_stop_token_ids(tokenizer)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_tokens = int(inputs["input_ids"].shape[1])
    inputs = {key: value.to(device) for key, value in inputs.items()}

    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_token_ids or None,
        )
    elapsed = time.perf_counter() - started

    generated_ids = outputs if is_encoder_decoder else outputs[:, input_tokens:]
    answer_ids = remove_reasoning(generated_ids[0].tolist(), tokenizer)
    if token_usage is not None:
        token_usage["input_tokens"] = input_tokens
        token_usage["output_tokens"] = int(generated_ids.shape[1])
        # Se tokeniza sin límite para saber si de verdad se perdió texto.
        prompt_tokens = len(tokenizer(prompt)["input_ids"])
        token_usage["prompt_tokens"] = prompt_tokens
        token_usage["truncated"] = prompt_tokens > input_tokens
        token_usage["hit_token_limit"] = (
            generated_ids.shape[1] >= max_new_tokens
            and int(generated_ids[0, -1]) not in stop_token_ids
        )
        token_usage["reasoning_tokens"] = (
            int(generated_ids.shape[1]) - len(answer_ids)
        )
        if token_usage["reasoning_tokens"]:
            # Con las marcas, para poder comprobar qué se ha quitado.
            token_usage["untrimmed_output"] = tokenizer.decode(
                generated_ids[0].tolist()
            )
    prediction = tokenizer.batch_decode(
        [answer_ids], skip_special_tokens=True
    )[0].strip()
    return prediction, elapsed, int(generated_ids.shape[1])


def evaluate_by_answer_status(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    answerable = [row for row in rows if row["has_answer"]]
    unanswerable = [row for row in rows if not row["has_answer"]]
    return {
        "overall": evaluate_predictions(rows),
        "answerable": evaluate_predictions(answerable),
        "unanswerable": evaluate_predictions(unanswerable),
    }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    test_data: list[dict[str, Any]],
    system_prompt: str,
    device: torch.device,
    context_mode: str,
    retriever: Any,
    max_length: int,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    rows = []
    for sample in test_data:
        context_id = None
        retrieval_score = None
        if context_mode == "retrieved":
            retrieved = retriever.retrieve(sample["question"])
            context = retrieved["context"]
            context_id = retrieved["context_id"]
            retrieval_score = retrieved["score"]
        elif context_mode == "original":
            context = sample["context"]
        else:
            context = ""

        prediction, generation_seconds, generated_tokens = generate_prediction(
            model,
            tokenizer,
            sample["question"],
            context,
            system_prompt,
            device,
            max_length,
            max_new_tokens,
        )
        rows.append(
            {
                "question": sample["question"],
                "reference": sample["answer"],
                "prediction": prediction,
                "has_answer": sample["has_answer"],
                "context_mode": context_mode,
                "retrieved_context_id": context_id,
                "retrieval_score": retrieval_score,
                "generation_seconds": generation_seconds,
                "generated_tokens": generated_tokens,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia y métricas para un modelo de generación de Hugging Face."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="ID de Hugging Face o ruta local.")
    parser.add_argument("--adapter", help="Ruta opcional a un adaptador PEFT/LoRA.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "data" / "questions_train.json",
        help="JSON de preguntas del que se obtiene el split de test.",
    )
    parser.add_argument(
        "--contexts",
        type=Path,
        default=ROOT / "data" / "contexts.json",
        help="JSON de contextos usado para preparar las preguntas.",
    )
    parser.add_argument(
        "--context-mode",
        choices=("retrieved", "original", "none"),
        default="retrieved",
        help="Contexto recuperado, contexto asociado al dataset o sin contexto.",
    )
    parser.add_argument(
        "--context-index",
        type=Path,
        default=DEFAULT_INDEX,
        help="Índice para --context-mode retrieved.",
    )
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT, help="Prompt de sistema en texto.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument(
        "--device",
        default="auto",
        help="Dispositivo de PyTorch (auto, cpu, cuda, ...).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size debe estar entre 0 y 1.")
    if args.max_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("--max-length y --max-new-tokens deben ser positivos.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible.")

    test_data = load_test_data(
        args.questions, args.contexts, args.test_size, args.seed
    )
    if args.context_mode == "retrieved" and not args.context_index.is_file():
        raise FileNotFoundError(
            f"No existe el índice de contextos: {args.context_index}. "
            "Ejecuta scripts/create_context_embeddings.py."
        )
    if not args.prompt.is_file():
        raise FileNotFoundError(f"No existe el prompt: {args.prompt}")
    system_prompt = args.prompt.read_text(encoding="utf-8").strip()
    
    retriever = (
        FallbackRetriever(
            str(args.context_index),
            device=device,
            threshold=0.60,
            margin=0.03,
            min_score=0.35,
            )
        if args.context_mode == "retrieved"
        else None
    )
    
    """
    retriever = (
        ContextRetriever(str(args.context_index), device=device)
        if args.context_mode == "retrieved"
        else None
    )
    """
    model, tokenizer = load_model(args.model, args.adapter, device)
    rows = evaluate_model(
        model,
        tokenizer,
        test_data,
        system_prompt,
        device,
        args.context_mode,
        retriever,
        args.max_length,
        args.max_new_tokens,
    )
    metrics = evaluate_by_answer_status(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    model_name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    config = {
        "model": args.model,
        "adapter": args.adapter,
        "questions": str(args.questions),
        "contexts": str(args.contexts),
        "context_mode": args.context_mode,
        "context_index": (
            str(args.context_index) if args.context_mode == "retrieved" else None
        ),
        "prompt": str(args.prompt),
        "test_size": args.test_size,
        "seed": args.seed,
        "test_examples": len(test_data),
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "device": str(device),
    }
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Modelo: {model_name}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Resultados: {args.output_dir}")


if __name__ == "__main__":
    main()
