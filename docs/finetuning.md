# Fine-tuning configurable

El pipeline unifica fine-tuning supervisado LoRA/QLoRA y evaluación en el mismo
split. GRPO permanece separado en sus scripts actuales.

## Modelos registrados

Los alias y sus IDs están en `configs/finetuning_models.json`:

- `qwen25-1.5b`: Qwen2.5-1.5B-Instruct, LoRA por defecto.
- `qwen25-7b`: Qwen2.5-7B-Instruct, LoRA por defecto.
- `qwen35-4b`: Qwen3.5-4B, QLoRA por defecto.
- `qwen35-9b`: Qwen3.5-9B, QLoRA por defecto y CUDA obligatoria.
- `gemma4-e2b`: Gemma 4 E2B Instruction-Tuned, registrado para evaluación base.
- `qwen4-35b-a3b`: Qwen4-35B-A3B, registrado para evaluación base.

**Compatibilidad:** el registro permite resolver los IDs, pero no garantiza que
los modelos multimodales funcionen con el loader causal actual. Gemma 4 y Qwen4
requieren comprobar/implementar su carga multimodal en Transformers antes de
usarlos en el sweep. Qwen4-35B-A3B es el checkpoint Qwen4 más pequeño publicado,
pero tiene unos 35B parámetros principales y alrededor de 3.8B activos por
token (más embeddings adicionales); no es viable cargarlo completo en una GPU
de 16 GB. Gemma 4 E2B tiene 2.3B parámetros efectivos y 5.1B contando embeddings.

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

# Elegir el índice de contextos y el nombre de la ejecución
uv run python scripts/training/run_finetuning.py `
  --model qwen25-1.5b `
  --prompt-strategy one `
  --prompt-family reasoning `
  --context-source local `
  --context-index models/context_embeddings_local.pt `
  --run-name qwen25_1p5b_reasoning_local_readme
```

Qwen3.5-9B requiere CUDA y memoria suficiente. Cada ejecución guarda sus artefactos
bajo su `--run-name`: usa uno distinto para repetirla. `--overwrite` reemplaza los
resultados existentes.

## GRPO y GRPO-RAG

Son ejecuciones de alto coste, y GRPO-RAG requiere el índice local. En Windows,
fuerza la salida UTF-8 en PowerShell:

```powershell
$env:PYTHONUTF8 = "1"
uv run python src/training/train_grpo.py --output models/grpo_readme
uv run python src/training/train_grpo_rag.py --output models/grpo_rag_readme --device cuda
```

## Comparación de estrategias RAG

El script `scripts/training/run_rag_sweep.py` compara por defecto **15 estrategias/controles**. Permite dos modos:

- `--mode base`: evalúa el modelo preentrenado original, sin adaptador LoRA/QLoRA. Es el modo recomendado para comparar el efecto del RAG sin mezclarlo con fine-tuning.
- `--mode finetune`: entrena un adaptador independiente para cada fuente de contexto. Es el modo anterior y sigue siendo el predeterminado para mantener compatibilidad.

En ambos modos se usa el mismo split reproducible y se guarda un directorio de resultados separado por estrategia. En modo `base`, el modelo se resuelve desde `configs/finetuning_models.json` y los resultados se guardan en `results/agents/rag_sweep/<run-name>/`. En modo `finetune`, los adaptadores y métricas se guardan en las carpetas habituales de fine-tuning.

| Fuente | Estrategia |
|---|---|
| `gold` | Control superior: contexto asociado a la pregunta en el dataset. |
| `local` | Retriever legacy: Bi-Encoder + bonus léxico. |
| `local_v2` | Retriever v2: Bi-Encoder + bonus léxico + Cross-Encoder. |
| `fallback` | Fallback local + web v2. |
| `fallback_v3` | Fallback adaptativo local/web v3. |
| `none` | Control sin contexto. |
| `bm25` | Recuperación léxica BM25. |
| `hybrid_rrf` | BM25 + búsqueda semántica fusionados con Reciprocal Rank Fusion. |
| `hybrid_rerank` | Hybrid RRF seguido de Cross-Encoder. |
| `multi_query` | Varias reformulaciones deterministas de la consulta, fusionadas con RRF. |
| `hyde` | Recuperación densa mediante documento hipotético (HyDE). |
| `iterative` | Dos pasadas: la segunda refina la consulta con términos de la primera evidencia. |
| `parent_child` | Recupera una oración hija y devuelve el documento padre completo. |
| `context_compression` | Recupera documentos y conserva las oraciones con términos relevantes para la pregunta. |
| `agentic` | Router heurístico que selecciona BM25, semántica o híbrido según la consulta. |

`gold` y `none` son controles, no retrievers. Los experimentos `multi_query`, `iterative`, `parent_child` y `context_compression` usan transformaciones deterministas para que la comparación sea reproducible y no requiera cargar otro LLM. HyDE construye por defecto un pseudo-documento determinista; para generar el documento hipotético con un modelo causal de Hugging Face, define `RAG_QUERY_GENERATOR_MODEL`. `agentic` es un router basado en reglas, no un agente LLM autónomo.

### Ejecución

```powershell
# Comparar las 15 estrategias con el modelo base (sin fine-tuning)
uv run python scripts/training/run_rag_sweep.py --mode base --model qwen25-1.5b --device cuda

# Probar primero los comandos sin ejecutar inferencia
uv run python scripts/training/run_rag_sweep.py --mode base --model qwen25-1.5b --dry-run

# Comparar solo algunos métodos con el modelo base
uv run python scripts/training/run_rag_sweep.py --mode base --model qwen25-1.5b --sources local bm25 hybrid_rrf hybrid_rerank --device cuda

# Mantener el experimento de fine-tuning
uv run python scripts/training/run_rag_sweep.py --mode finetune --model qwen25-1.5b --epochs 1 --prompt-strategy few

# Sobrescribir resultados de un sweep base existente
uv run python scripts/training/run_rag_sweep.py --mode base --model qwen25-1.5b --overwrite --device cuda
```

En modo base se pueden reenviar opciones del evaluador como `--device`, `--max-length`, `--max-new-tokens`, `--prompt-mode`, `--test-size` y `--seed`. En modo fine-tuning se pueden reenviar opciones como `--epochs`, `--prompt-strategy` y `--prompt-family`. No se admite pasar un adaptador en modo base.

**Interpretación:** el modo base mide el rendimiento downstream de cada estrategia RAG con el mismo generador congelado; no es una métrica aislada del retriever. Para medir exclusivamente la recuperación, utiliza además el audit de retrieval (Hit@k, MRR y NDCG). El modo fine-tune mide el rendimiento después de adaptar el generador a cada fuente de contexto.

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


### CSV comparativo de resultados

Al terminar un sweep, `run_rag_sweep.py` recopila automáticamente todos los
`metrics.json` encontrados bajo `results/agents/rag_sweep/` y genera
`comparison.csv`. Incluye una fila por experimento, metadatos de configuración
y métricas globales, de preguntas respondibles y no respondibles (EM, F1, BLEU
y ROUGE).

También se puede regenerar el CSV a partir de resultados ya existentes, sin
cargar modelos ni ejecutar inferencias:

```powershell
uv run python scripts/training/run_rag_sweep.py --aggregate-only
```

Para indicar otra carpeta o una ruta de salida:

```powershell
uv run python scripts/training/run_rag_sweep.py --aggregate-only --results-dir results/agents/rag_sweep --csv-output results/agents/rag_sweep/comparison.csv
```

Los resultados sin `metrics.json` no se incluyen; los ficheros JSON inválidos
se notifican como omitidos. El CSV se escribe en UTF-8 con BOM para facilitar
su apertura en Excel.
