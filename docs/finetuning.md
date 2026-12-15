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

El script `scripts/training/run_rag_sweep.py` ejecuta por defecto **15 experimentos independientes**. Cada estrategia usa el mismo pipeline, modelo, split, seed, prompt e hiperparámetros; solo cambia la forma de obtener el contexto.

| Fuente | Estrategia |
|---|---|
| `gold` | Control: contexto de referencia del dataset. |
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

`gold` y `none` son controles, no retrievers. Los experimentos `multi_query`, `iterative`, `parent_child` y `context_compression` usan transformaciones deterministas para que la comparación sea reproducible y no requiera cargar otro LLM. HyDE construye por defecto un pseudo-documento determinista; para generar el documento hipotético con un modelo causal de Hugging Face, define `RAG_QUERY_GENERATOR_MODEL` con el identificador o ruta local del modelo. Esa generación se ejecuta en CPU para no reservar VRAM durante el fine-tuning. `agentic` es un router basado en reglas, no un agente LLM autónomo.

### Ejecución

```powershell
# Mostrar los 15 comandos sin entrenar
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --dry-run

# Ejecutar todos los experimentos
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --epochs 1 --prompt-strategy few

# Ejecutar una selección
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --sources local_v2 bm25 hybrid_rrf hybrid_rerank

# Permitir sobrescribir resultados anteriores
uv run python scripts/training/run_rag_sweep.py --model qwen25-1.5b --overwrite
```

Cada ejecución usa un nombre independiente con el patrón `<modelo>-rag-<fuente>` y guarda su adaptador y resultados en las carpetas habituales. Los entrenamientos se ejecutan secuencialmente para no mantener varios modelos generativos ocupando VRAM a la vez. Si uno falla, el sweep continúa con los siguientes; `--fail-fast` detiene el proceso en el primer error.

La implementación BM25 está incluida en el repositorio y no requiere una dependencia adicional. Los enfoques que usan Cross-Encoder comparten el Bi-Encoder dentro de cada retriever cuando es posible. Los métodos web (`fallback` y `fallback_v3`) dependen del proveedor externo y pueden variar entre ejecuciones.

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
