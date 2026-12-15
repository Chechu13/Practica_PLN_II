# Generación de respuestas fundamentadas — PLN II

Práctica obligatoria evaluable de Procesamiento del Lenguaje Natural II,
Grado en Inteligencia Artificial, Universidad Rey Juan Carlos.

## Descripción

Se comparan enfoques para responder de forma factual y concisa a preguntas en
inglés usando modelos de lenguaje y párrafos de Wikipedia. El corpus facilitado
para la práctica es una variante de SQuAD v2. El sistema debe abstenerse cuando
no dispone de evidencia suficiente.

**Autores:** Jesús Humanes Cuadrado y David Hernández Esteban.

El código se organiza en `src/` (componentes), `scripts/` (ejecución),
`data/`, `models/`, `prompts/`, `results/` y `tests/`. Consulta el [índice de
documentación](docs/index.md) para guías, protocolos y análisis ampliados.

## Instalación

Requiere Python 3.12 y [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Chechu13/Practica_PLN_II.git
cd Practica_PLN_II
uv sync
```

La [guía de inicio](docs/getting_started.md) explica cómo preparar el entorno
y generar el índice local.

## Ejecución

Ejecuta los comandos desde la raíz del repositorio.

**Pruebas:**

```bash
uv run pytest
```

**Generar el índice local** (la ruta predeterminada ya está versionada; usa
`--output` para no sobrescribirla):

```bash
uv run python scripts/create_context_embeddings.py --output models/context_embeddings_local.pt
```

**Evaluar un modelo con retrieval:**

```powershell
uv run python scripts/experiments/infer_and_evaluate.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --context-index models/context_embeddings_local.pt `
  --output-dir results/experiments/readme_inference
```

Este comando usa el índice local y fallback v3; cuando la evidencia local no se
acepta, puede consultar la web. Las instrucciones para modos sin contexto,
adaptadores y parámetros están en la [guía de inicio](docs/getting_started.md).

**Entrenamiento supervisado LoRA y prompting:**

```powershell
uv run python scripts/training/run_finetuning.py --list-models
uv run python scripts/training/run_finetuning.py `
  --model qwen25-1.5b `
  --prompt-strategy one `
  --prompt-family reasoning `
  --context-source local `
  --context-index models/context_embeddings_local.pt `
  --run-name qwen25_1p5b_reasoning_local_readme
```

Para QLoRA de Qwen3.5-9B se requiere CUDA y memoria suficiente:

```powershell
uv run python scripts/training/run_finetuning.py `
  --model qwen35-9b `
  --prompt-strategy few `
  --context-source gold `
  --run-name qwen35_9b_few_readme
```

Consulta [fine-tuning](docs/finetuning.md) para estrategias, opciones y
artefactos; para comparación de prompts de razonamiento, consulta su
[protocolo](docs/experiments/reasoning_prompt_experiment.md).
Cada ejecución guarda sus artefactos bajo el `--run-name` indicado. Usa un
nombre distinto para repetirla; `--overwrite` permite reemplazar resultados
existentes y debe usarse solo si se desea hacerlo.

**Comparar retrieval y fallback sin llamadas web:**

```powershell
uv run python scripts/experiments/compare_retrieval_fallback.py `
  --offline `
  --output results/retrieval_fallback_comparison_readme
```

La [guía de retrieval](docs/experiments/retrieval_quality_evaluation.md)
describe la variante online, parámetros y métricas.

**Ejecutar el baseline single-agent:**

```powershell
uv run python scripts/agents/run_single_agent.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --retriever fallback_v3 `
  --prompt-mode few-shot `
  --output-dir results/agents/readme_single_agent
```

Para la variante LangGraph:

```powershell
uv sync --extra agentic
uv run python scripts/agents/run_single_agent_langgraph.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --adapter models/prompt_training/qwen_lora_few `
  --retriever fallback_v3 `
  --prompt-mode few-shot `
  --few-shot-examples 4 `
  --seed 42 `
  --max-length 2048 `
  --output-dir results/agents/readme_langgraph
```

Consulta la [guía de agentes](docs/agents/single-agent.md) para el protocolo y
los resultados.

**Entrenamiento GRPO y GRPO-RAG:** son ejecuciones de alto coste; GRPO-RAG
requiere el índice local. En Windows, fuerza salida UTF-8 en PowerShell:

```powershell
$env:PYTHONUTF8 = "1"
uv run python src/training/train_grpo.py --output models/grpo_readme
uv run python src/training/train_grpo_rag.py --output models/grpo_rag_readme --device cuda
```

## Experimentos

### Datos y evaluación

El corpus contiene **350 preguntas** y **20.233 contextos**. En las preguntas,
50 respuestas de referencia y 100 IDs de contexto son nulos. Se usan EM y F1
para las respuestas concisas; Hit@K y MRR para el ranking de contextos; y
cobertura, abstención, falsos aceptados y latencia para valorar el sistema
completo, incluida su eficiencia. Varias comparaciones usan una partición
80/20 con semilla 42; otras evalúan 70 preguntas o auditan retrieval sobre 250.
Por ello, los resultados de abajo describen sus respectivos protocolos y no
constituyen una única clasificación controlada.

### Propuestas y resultados

El código de los Transformers propios está en `src/modelos/`; los modelos,
LoRA/QLoRA y GRPO en `src/training/` y `scripts/`; retrieval en `src/retrieval/`;
los agentes en `src/agents/` y `scripts/agents/`; y las plantillas en `prompts/`.

#### Generación de respuestas

Mejor resultado disponible por enfoque o familia de modelos; EM y F1 se
expresan en porcentaje. Los conjuntos de evaluación no son idénticos.

| Enfoque / instancia | EM | F1 | Evaluación |
|---|---:|---:|---|
| Decoder propio | 22,86 | 22,86 | 70 preguntas |
| Encoder-decoder propio | 22,86 | 22,86 | 70 preguntas |
| Qwen2.5-7B con LoRA y fallback (referencia Hugging Face) | 45,71 | 46,57 | 70 preguntas |
| Qwen base + contexto / fallback | 15,71 / 18,57 | 30,85 / 36,87 | 70 preguntas |
| Qwen fine-tuned + contexto / fallback | 71,43 / 68,57 | 75,35 / 73,96 | 70 preguntas |
| Qwen2.5-7B: LoRA zero / one / few | 78,57 / 58,57 / 75,71 | 81,86 / 67,28 / 79,86 | 70 preguntas |
| Qwen2.5-1.5B LoRA zero (mejor de su familia en F1) | 67,14 | 75,14 | 70 preguntas |
| Qwen3.5-9B QLoRA one (mejor de su familia) | 78,57 | 81,55 | 70 preguntas |
| Qwen2.5-1.5B: GRPO / GRPO-RAG | 0 / 45,71 | 9,47 / 49,56 | 70 preguntas |
| Qwen2.5-1.5B one reasoning (mejor prompt de razonamiento) | 71,43 | 79,49 | 70 preguntas |
| Gemma 4 E4B: base / fine-tuned | 4,29 / 0 | 20,15 / 18,89 | 70 preguntas |
| Single-agent Qwen2.5-1.5B sin contexto | 22,86 | 23,05 | 70 preguntas |
| Single-agent Qwen2.5-7B con retrieval | 55,71 | 62,97 | 70 preguntas |
| Qwen2.5-7B LoRA few + fallback v3 + LangGraph | 78,57 | 84,68 | 70 preguntas |

#### Recuperación y fallback

Hit@K mide si aparece el contexto Gold; la auditoría incluye 250 preguntas.
Las métricas de fallback corresponden a 70 preguntas, 51 con contexto Gold.

| Retrieval | Hit@1 | Hit@5 | Hit@10 |
|---|---:|---:|---:|
| Semántico | 80,40% | 93,20% | 96,00% |
| BM25 | 80,40% | 91,20% | 96,40% |
| Híbrido | **86,00%** | **97,20%** | **98,00%** |

| Fallback | Cobertura | Aceptación de respondibles | Abstención de no respondibles | Falsos aceptados |
|---|---:|---:|---:|---:|
| v1 | 70,00% | 76,67% | 70,00% | 30,00% |
| v2 | 70,00% | 78,33% | **80,00%** | **20,00%** |
| v3 | **91,43%** | **100,00%** | 60,00% | 40,00% |

v3 maximiza cobertura en esta evaluación; v2 es más conservador y obtiene menos
falsos aceptados. No hay un ganador independiente del equilibrio que se quiera
priorizar.

#### Coste y lectura de resultados

En la comparación de Qwen2.5-7B, la latencia media fue 1,800 s para LoRA zero,
0,417 s para one y 0,329 s para few: zero obtuvo el mayor F1, mientras que few
fue más rápido. LangGraph registró F1 84,68 frente a 84,17 sin LangGraph; una
diferencia de 0,51 puntos no demuestra por sí sola una mejora estadísticamente
significativa. Estas cifras son observaciones de ejecuciones concretas, no una
clasificación común entre experimentos.

Fuentes de las puntuaciones: [comparación de modelos y prompting](results/rag_prompt_comparison_6models/summary_metrics.csv),
[métricas del decoder propio](results/custom_decoder_predictions.json) y del
[encoder-decoder](results/encoder_decoder_metrics.json),
[auditoría de retrieval](results/rag_audit_2026-10-29/retrieval_metrics.csv),
[fallback](results/retrieval_fallback_comparison_online/fallback_metrics.json),
[Gemma 4](results/gemma4_comparison/gemma4_e4b/) y [agentes](results/agents/).
Los protocolos enlazados explican el tamaño de cada evaluación y sus
limitaciones.

El [resumen ampliado](docs/project_overview.md) conserva análisis y resultados
por experimento. Las guías de [fine-tuning](docs/finetuning.md),
[retrieval/fallback](docs/experiments/retrieval_quality_evaluation.md) y
[agentes](docs/agents/single-agent.md) describen cómo reproducir cada propuesta.
