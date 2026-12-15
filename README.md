# NLP II — Grounded Question Answering

> Práctica de **Procesamiento del Lenguaje Natural II** del Grado en Inteligencia Artificial.
>
> Proyecto experimental de respuesta a preguntas factuales en inglés mediante recuperación de contexto (*retrieval-augmented generation*, RAG), modelos Transformer y evaluación cuantitativa.

## Descripción

El objetivo es generar respuestas fundamentadas en una colección local de contextos procedentes de Wikipedia. El proyecto explora distintas estrategias de recuperación y generación, desde arquitecturas Transformer implementadas con PyTorch hasta modelos de Hugging Face, incluido **Qwen2.5-7B-Instruct ajustado mediante LoRA**.

La evaluación utiliza Exact Match (EM) y F1 a nivel de tokens. En el experimento de prompting también se analizan por separado las preguntas respondibles y no respondibles, la latencia y el consumo de memoria.

## Enfoques explorados

- Preprocesado y análisis exploratorio del corpus.
- Recuperación semántica mediante embeddings con `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`.
- Recuperación híbrida que combina similitud semántica y señales léxicas.
- Recuperación con *fallback* externo en experimentos específicos.
- Decoder Transformer y Encoder-Decoder Transformer implementados con PyTorch.
- Modelos de Hugging Face como referencia.
- Fine-tuning de `Qwen/Qwen2.5-7B-Instruct` mediante adaptadores LoRA.
- Experimento independiente QLoRA de `Qwen/Qwen3.5-9B` con cuantización NF4.
- Comparación entre modelo base y modelos ajustados.
- Estudio de estrategias de prompting **zero-shot, one-shot y few-shot**, con adaptadores entrenados por separado.

## Resultados

### Experimento previo: recuperación con y sin fallback

Esta tabla corresponde a un experimento anterior sobre 70 preguntas de test. Se conserva por separado del estudio de prompting porque las configuraciones no son idénticas.

| Configuración | EM (%) | F1 (%) | N |
|---|---:|---:|---:|
| Qwen Base + Context | 15.71 | 30.85 | 70 |
| Qwen Base + Fallback | 18.57 | 36.87 | 70 |
| Qwen Fine-tuned + Context | **71.43** | **75.35** | 70 |
| Qwen Fine-tuned + Fallback | 68.57 | 73.96 | 70 |

### Comparación de prompting y adaptadores LoRA

El conjunto contiene 350 ejemplos. Con `train_test_split(test_size=0.2, random_state=42)`, se utilizan 280 para entrenamiento y 70 para test. La evaluación del notebook compara el modelo base (`BASE`) con tres adaptadores: `FT_zero`, `FT_one` y `FT_few`.

Resultados registrados en la ejecución más reciente:

| Modelo | EM (%) | F1 (%) | F1 respondibles (%) | F1 no respondibles (%) | Tiempo medio de generación (s) |
|---|---:|---:|---:|---:|---:|
| BASE | 15.71 | 31.11 | 40.33 | 0.00 | 4.651 |
| FT_zero | **78.57** | **81.86** | 78.34 | 93.75 | 1.800 |
| FT_one | 58.57 | 67.28 | 65.00 | 75.00 | 0.417 |
| FT_few | 75.71 | 79.86 | 75.75 | 93.75 | **0.329** |

Cada condición obtuvo 70 predicciones correctas en el sentido de que no hubo errores de ejecución; esto no significa que todas las respuestas fueran correctas. Los valores de EM y F1 evalúan la calidad de las predicciones.

En esta ejecución, `FT_zero` obtuvo el mejor EM y F1 global. `FT_few` quedó aproximadamente **2 puntos de F1** por debajo y tuvo la menor latencia media de generación. `FT_one` quedó por debajo de las otras dos variantes ajustadas. La mejora de los adaptadores frente a BASE es notable en este conjunto de test.

Estas observaciones son descriptivas y corresponden a una ejecución concreta: no demuestran por sí solas significación estadística ni que una estrategia sea universalmente superior. La diferencia pequeña entre `FT_zero` y `FT_few` debe interpretarse con prudencia.

### Eficiencia y análisis de errores

Además de las métricas globales, el experimento guarda tablas específicas para comparar latencia, resultados por tipo de pregunta y diferencias entre estrategias:

- `efficiency_table.csv`: F1, latencia media y percentil 95, velocidad de generación y VRAM máxima.
- `quality_table.csv`: EM, F1 global y F1 por tipo de pregunta.
- `improvement_table.csv`: mejora de cada adaptador respecto a BASE.
- `strategy_table.csv`: diferencias de F1, EM y tiempo entre estrategias.
- `error_table.csv`: análisis de respuestas vacías y errores de ejecución.

Los resultados completos y las predicciones de esta ejecución se guardan en `results/rag_prompt_comparison/`, incluyendo `summary_metrics.csv`, `all_predictions.csv` y las predicciones individuales por modelo. Los CSV parciales permiten inspeccionar el progreso de una ejecución interrumpida.

## Datos y métricas

Las métricas utilizadas son:

- **Exact Match (EM):** indica si la predicción normalizada coincide exactamente con la respuesta de referencia.
- **F1 token-level:** mide el solapamiento entre los tokens de la predicción y la referencia.
- **Answerable F1:** F1 calculado para las preguntas respondibles.
- **Unanswerable F1:** F1 calculado para las preguntas no respondibles.
- **Latencia de generación:** tiempo dedicado a generar la respuesta, separado del tiempo de recuperación cuando corresponde.
- **Tokens/s y VRAM máxima:** medidas complementarias de eficiencia.

La implementación general de las métricas está en `src/evaluate.py`. La interpretación de las métricas por tipo de pregunta depende de cómo estén definidas las referencias y las predicciones vacías en el experimento.

## Estructura del proyecto

La estructura puede evolucionar entre experimentos. Las carpetas principales son:

```text
.
├── data/                 # Datos y contextos
├── models/               # Embeddings y adaptadores/modelos
├── notebooks/            # Análisis y notebooks experimentales
├── prompts/              # Prompts de las distintas estrategias
├── reports/              # Informes
├── results/              # Métricas y predicciones generadas
├── scripts/
│   ├── create_context_embeddings.py
│   └── experiments/      # Scripts de experimentación y entrenamiento
└── src/
    ├── modelos/
    ├── preprocess/
    ├── retrieval/
    └── evaluate.py
```

### Artefactos del experimento de prompting

- `scripts/experiments/train_qwen_prompt.py`: entrenamiento con selección de estrategia mediante `--prompt zero|one|few`.
- `models/prompt_training/qwen_lora_zero/`: adaptador zero-shot.
- `models/prompt_training/qwen_lora_one/`: adaptador one-shot.
- `models/prompt_training/qwen_lora_few/`: adaptador few-shot.
- `results/prompt_training/`: prompts guardados durante el entrenamiento, si están disponibles localmente.
- `notebooks/comparacion_finetuning_prompts.ipynb`: notebook de comparación.
- `notebooks/gemma4_comparison.ipynb`: comparación de Gemma 4 E4B y 12B mediante QLoRA, con contextos congelados de `fallback_v3`, evaluación base/fine-tuned y análisis de errores.
- `results/rag_prompt_comparison/`: métricas, tablas, contextos recuperados y predicciones generadas.

### Prompts orientados al razonamiento (Issue #4)

Se ha añadido un experimento separado para comparar los prompts controlados
con instrucciones que guían un análisis interno de la pregunta y la evidencia,
sin mostrar ese análisis en la respuesta final. El fine-tuning sigue
supervisando únicamente la respuesta factual de referencia; no se generan
trazas de razonamiento artificiales.

Entrenamiento:

```bash
uv run python scripts/experiments/train_qwen_reasoning_prompt.py --prompt zero_reasoning
uv run python scripts/experiments/train_qwen_reasoning_prompt.py --prompt one_reasoning
uv run python scripts/experiments/train_qwen_reasoning_prompt.py --prompt few_reasoning
```

Comparación emparejada en el test reservado (misma partición y mismos contextos congelados):

```bash
uv run python scripts/experiments/compare_reasoning_prompts.py --conditions zero zero_reasoning
uv run python scripts/experiments/compare_reasoning_prompts.py --conditions one one_reasoning
uv run python scripts/experiments/compare_reasoning_prompts.py --conditions few few_reasoning
```

Los adaptadores y resultados se guardan bajo `models/prompt_training_reasoning/`
y `results/reasoning_prompt_comparison/`, separados de los experimentos
anteriores. El protocolo, las limitaciones y los criterios de interpretación se
describen en `docs/experiments/reasoning_prompt_experiment.md`.

### Experimento QLoRA de Qwen3.5-9B

El experimento independiente se ejecuta explícitamente por estrategia y no
modifica los adaptadores anteriores:

```bash
uv run python scripts/experiments/train_qwen35_9b_qlora.py --prompt zero
uv run python scripts/experiments/train_qwen35_9b_qlora.py --prompt one
uv run python scripts/experiments/train_qwen35_9b_qlora.py --prompt few
```

Requiere CUDA, `bitsandbytes` y una GPU con memoria suficiente. Los artefactos
se guardan en `models/prompt_training_controlled_qwen35_9b/` y
`results/prompt_training_controlled_qwen35_9b/`; el script exige `--overwrite`
para reutilizar una estrategia ya existente. La evaluación emparejada sobre
DEV se ejecuta, después del entrenamiento, con:

```bash
uv run python scripts/experiments/evaluate_qwen35_9b_qlora.py --prompt zero
```

### Inferencia y evaluación de otros modelos

`scripts/experiments/infer_and_evaluate.py` permite evaluar un modelo causal o
encoder-decoder compatible con `transformers` sobre el mismo split de test
(20 %, semilla 42). Por defecto usa recuperación semántica y el prompt
`prompts/primer.md`:

```bash
uv run python scripts/experiments/infer_and_evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct
```

Para evaluar un adaptador LoRA, pasa también el modelo base y su ruta. Se puede
seleccionar el contexto recuperado (`retrieved`, predeterminado), el contexto
original asociado a cada pregunta (`original`) o no proporcionar contexto
(`none`):

```powershell
uv run python scripts/experiments/infer_and_evaluate.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --adapter models/prompt_training_controlled/qwen_lora_controlled_zero `
  --context-mode retrieved `
  --prompt prompts/controlled_zero.md `
  --output-dir results/experiments/qwen7b_zero
```

El modo `retrieved` requiere el índice `models/context_embeddings.pt`. El
script guarda `predictions.json`, `metrics.json` (globales, respondibles y no
respondibles) y `experiment_config.json` en `results/experiments/inference/` o
en la ruta indicada con `--output-dir`. Se pueden ajustar el split, dispositivo
y límites de tokens mediante sus opciones de línea de comandos.

Los adaptadores LoRA y algunos resultados son artefactos locales; su presencia en la estructura descrita no implica que todos los modelos estén versionados en Git.

## Instalación

El proyecto utiliza **Python 3.12** y gestiona las dependencias mediante `uv`.

```bash
git clone https://github.com/Chechu13/Practica_PLN_II.git
cd Practica_PLN_II
uv sync
```

El proyecto está configurado para utilizar versiones de PyTorch compatibles con **CUDA 12.8** en Windows.

Para generar o regenerar los embeddings de los contextos:

```bash
uv run python scripts/create_context_embeddings.py
```

## Reproducibilidad

Para que las comparaciones sean interpretables:

1. Mantén fija la partición de entrenamiento y test.
2. Utiliza el mismo recuperador local `ContextRetriever` y los mismos contextos recuperados para todos los modelos comparados.
3. No actives el *fallback* web en el experimento de prompting, ya que introduciría información externa.
4. Comprueba que cada adaptador se evalúe con la estrategia de prompt que le corresponde y, cuando estén guardados, con los prompts usados durante el entrenamiento.
5. Conserva las predicciones individuales y las métricas junto con la configuración de generación.

El tiempo medido depende del hardware, la carga de la GPU y la configuración de generación. Los resultados publicados aquí deben entenderse como los de la ejecución registrada, no como garantías de rendimiento en otro equipo.

## Estado del proyecto

🚧 **En desarrollo.**

El proyecto reúne experimentos de recuperación, generación y fine-tuning con LoRA. La comparación más reciente sugiere que el ajuste mejora notablemente el rendimiento frente al modelo base y que `FT_zero` y `FT_few` ofrecen resultados globales cercanos, con distintas latencias. Conviene validar los prompts exactos y repetir las evaluaciones antes de formular conclusiones definitivas.

---

**Universidad Rey Juan Carlos — Grado en Inteligencia Artificial**  
**Procesamiento del Lenguaje Natural II**


## Pipeline unificado de fine-tuning supervisado

Se ha incorporado un punto de entrada configurable para entrenar adaptadores LoRA/QLoRA
y evaluar automáticamente el modelo sobre el mismo split reservado:

- Modelos registrados: Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct y Qwen3.5-9B.
- Estrategias: zero-shot, one-shot y few-shot; prompts controlados o de razonamiento.
- Contexto: gold del dataset (predeterminado), retrieval local, fallback local/web o sin contexto.
- Artefactos por ejecución: adaptador, configuración, split, prompt, demostraciones,
  historial de entrenamiento, predicciones y métricas.

Ejemplo:

```bash
uv run python scripts/training/run_finetuning.py --model qwen25-1.5b
uv run python scripts/training/run_finetuning.py --model qwen25-1.5b --prompt-strategy one --prompt-family reasoning --context-source local
uv run python scripts/training/run_finetuning.py --model qwen35-9b --prompt-strategy few
uv run python scripts/training/run_finetuning.py --list-models
```

La tokenización compartida entre entrenamiento y evaluación preserva las instrucciones
y la pregunta, y recorta únicamente el contexto cuando se supera el presupuesto.
La documentación de opciones y artefactos está en `docs/finetuning.md`.


## Evaluación de calidad de retrieval y fallback

El script scripts/experiments/compare_retrieval_fallback.py compara v1, v2 y v3
sobre la misma partición estratificada (por defecto, 20 % de test y semilla 42).
Genera métricas de ranking local, decisiones de fallback, evidencia literal y
latencia.

Primero se recomienda ejecutar el modo offline, que no depende de la disponibilidad
del proveedor de búsqueda web:

```powershell
uv run python scripts/experiments/compare_retrieval_fallback.py --offline
```

Para evaluar también las rutas web y la política completa de cada fallback:

```powershell
uv run python scripts/experiments/compare_retrieval_fallback.py --output results/retrieval_fallback_comparison_online
```

Artefactos generados en la carpeta de salida:

- retrieval_metrics.csv/json: Hit Rate@K, Precision@K, Recall@K, MRR y nDCG@K,
  además de una comprobación literal de presencia de la respuesta en los top-K.
- fallback_metrics.csv/json: cobertura, aceptación de respondibles, abstención
  de no respondibles, falsos aceptados, coincidencia con el contexto Gold,
  presencia literal de la respuesta y latencia.
- per_question.csv: diagnóstico por pregunta y versión.
- predictions.json: resultados detallados, scores, rutas y contextos seleccionados.
- report.md: informe resumido con las limitaciones metodológicas.
- run_config.json: configuración exacta de la ejecución.

Las métricas de ranking utilizan el único ID de contexto Gold anotado por pregunta.
Por tanto, evalúan recuperación de esa evidencia concreta, no todos los documentos
que podrían responder correctamente. La coincidencia literal de la respuesta es
una heurística diagnóstica: no reconoce necesariamente alias o paráfrasis. Los
resultados web no tienen etiquetas Gold equivalentes y deben revisarse por separado.
v3 comparte el recuperador local de v2, por lo que sus métricas de ranking local
deben coincidir; su diferencia principal está en la política de aceptación y fallback.


## Arquitectura single-agent

Se incorpora un primer baseline agentic para QA factual: un único agente recibe la pregunta, consulta el retriever configurado una vez y genera la respuesta mediante una única llamada al LLM. El retriever es una herramienta convencional, no un segundo agente. No hay delegación, comunicación entre agentes ni bucle de crítica.

- Implementación: `src/agents/single_agent.py`.
- Diseño y protocolo experimental: `docs/agents/single-agent.md`.
- Tests: `tests/test_single_agent.py`.

El agente no carga ni entrena modelos: recibe un backend de generación y un retriever por inyección de dependencias. Así podremos comparar agente único y multiagente manteniendo fijo el modelo, prompt, retrieval y conjunto de evaluación.
