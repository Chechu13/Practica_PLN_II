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

## Sweep de fine-tuning por estrategia de contexto

Para comparar el efecto del contexto, `scripts/training/run_rag_sweep.py`
lanza secuencialmente un fine-tuning independiente por cada una de las cinco
fuentes soportadas por el pipeline: `gold`, `local`, `fallback`,
`fallback_v3` y `none`. El entrenamiento se delega en
`run_finetuning.py`; por tanto, se mantienen el mismo modelo, split, seed,
prompt y parámetros salvo la fuente de contexto.

```powershell
# Ejecutar los cinco experimentos con los valores por defecto
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b

# Un epoch, prompt few-shot y Qwen2.5-7B
uv run python scripts/training/run_rag_sweep.py --model qwen25-7b --epochs 1 --prompt-strategy few

# Ejecutar solo algunas fuentes
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --sources local fallback fallback_v3

# Comprobar los comandos sin lanzar entrenamientos
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --dry-run
```

Cada ejecución usa un nombre independiente con el patrón
`<modelo>-rag-<fuente>` y guarda su adaptador y resultados en las carpetas
habituales. Los entrenamientos se ejecutan uno detrás de otro para no mantener
varios modelos ocupando VRAM simultáneamente. Si uno falla, el sweep continúa
con los siguientes; `--fail-fast` cambia ese comportamiento y detiene el
proceso en el primer error. Los argumentos adicionales se reenvían al pipeline
normal, excepto `--context-source` y `--run-name`, que controla el sweep.

Nota: `gold` y `none` son controles de contexto (contexto de referencia y sin
contexto), no retrievers RAG propiamente dichos. Se incluyen para comparar los
retrievers contra referencias útiles.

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
