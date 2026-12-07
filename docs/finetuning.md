# Fine-tuning configurable

El pipeline unifica fine-tuning supervisado LoRA/QLoRA y evaluación en el mismo
split. GRPO permanece separado en sus scripts actuales.

## Modelos registrados

Los alias y sus IDs están en `configs/finetuning_models.json`:

- `qwen25-1.5b`: Qwen2.5-1.5B-Instruct, LoRA por defecto.
- `qwen25-7b`: Qwen2.5-7B-Instruct, LoRA por defecto.
- `qwen35-9b`: Qwen3.5-9B, QLoRA por defecto y CUDA obligatoria.

## Ejemplos

```powershell
# LoRA con prompt zero-shot y contexto gold del dataset
uv run python scripts/training/run_finetuning.py --model qwen25-1.5b

# Fine-tuning one-shot con el prompt de razonamiento y retrieval local
uv run python scripts/training/run_finetuning.py --model qwen25-1.5b --prompt-strategy one --prompt-family reasoning --context-source local

# QLoRA Qwen3.5-9B, few-shot
uv run python scripts/training/run_finetuning.py --model qwen35-9b --prompt-strategy few --context-source gold

# Listar los modelos disponibles
uv run python scripts/training/run_finetuning.py --list-models
```

## Contexto

- `gold`: contexto asociado originalmente a cada pregunta en el dataset. Es el
  valor predeterminado para evitar entrenar con un retrieval potencialmente
  incorrecto.
- `local`: recupera contexto del índice local.
- `fallback`: usa el fallback local + web de la implementación v2.
- `fallback_v3`: usa el fallback híbrido v3, con umbral local 0.60, margen 0.03 y score mínimo 0.35.
- `none`: entrena y evalúa sin contexto.

En los modos `gold`, `local` y `fallback`, los ejemplos respondibles de train
que se quedan sin contexto se excluyen para no supervisar respuestas sin evidencia.
La exclusión queda registrada en `excluded_training_samples.json`. El test no se
filtra: se evalúa completo, incluidos los casos sin contexto. En el modo `none`
se conservan los ejemplos para medir el baseline sin contexto.

En los modos `local`, `fallback` y `fallback_v3`, los fallos de retrieval se registran y se
continúa con contexto vacío en evaluación; no se confunden con una abstención del modelo.
El modo `fallback_v3` puede consultar la web cuando el resultado local no supera
los criterios de aceptación.

## Artefactos

Cada ejecución crea:

- `models/finetuning/<run-name>/`: adaptador PEFT, tokenizer y metadata.
- `results/finetuning/<run-name>/`: configuración, split, prompt, demostraciones,
  historial de loss, predicciones y métricas.

Los resultados incluyen EM, F1, BLEU y ROUGE del evaluador del proyecto, separados
para preguntas respondibles y no respondibles, además de tasa de abstención,
latencia y tokens generados.

El prompt de sistema y la pregunta se preservan durante la tokenización. Cuando
la entrada supera el presupuesto, solo se recorta el contexto. La misma función
se usa en entrenamiento y evaluación. Los artefactos existentes no se sobrescriben
salvo que se pase `--overwrite`.
