# Guía ampliada de experimentos y resultados

Este documento conserva el desarrollo ampliado del README anterior. El
[README de entrega](../README.md) contiene el resumen y las tablas comparativas
solicitadas en el enunciado.

> Práctica de **Procesamiento del Lenguaje Natural II** del Grado en Inteligencia Artificial.
>
> Proyecto experimental de respuesta a preguntas factuales en inglés mediante recuperación de contexto (*retrieval-augmented generation*, RAG), modelos Transformer y evaluación cuantitativa.

## Descripción

El objetivo es generar respuestas fundamentadas en una colección local de contextos procedentes de Wikipedia. El proyecto explora distintas estrategias de recuperación y generación, desde arquitecturas Transformer implementadas con PyTorch hasta modelos de Hugging Face, incluido **Qwen2.5-7B-Instruct ajustado mediante LoRA**.

La evaluación utiliza Exact Match (EM) y F1 a nivel de tokens. En el experimento de prompting también se analizan por separado las preguntas respondibles y no respondibles, la latencia y el consumo de memoria.

El [índice de documentación](index.md) reúne las guías de inicio,
arquitectura, pruebas y experimentos.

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
├── configs/              # Configuración de modelos y experimentos
├── data/                 # Preguntas y contextos
├── docs/                 # Guías, protocolos y convenciones
├── models/               # Índices, adaptadores y artefactos de modelos
├── notebooks/            # Análisis y notebooks experimentales
├── prompts/              # Prompts de las distintas estrategias
├── reports/              # Informes
├── results/              # Métricas, predicciones y salidas
├── scripts/
│   ├── agents/
│   ├── experiments/
│   └── training/
├── src/
│   ├── agents/
│   ├── evaluation/
│   ├── models/
│   ├── preprocess/
│   ├── retrieval/
│   ├── training/
│   └── evaluate.py
├── tests/                # Pruebas automatizadas
└── main.py               # Consola para preguntar a los sistemas evaluados
```

La estructura es orientativa y omite archivos de configuración y artefactos
individuales. Las convenciones de idioma y nombres están en
[conventions.md](conventions.md).

### Artefactos del experimento de prompting

- `scripts/experiments/train_qwen_prompt.py`: entrenamiento con selección de estrategia mediante `--prompt zero|one|few`.
- `models/prompt_training/qwen_lora_zero/`: adaptador zero-shot.
- `models/prompt_training/qwen_lora_one/`: adaptador one-shot.
- `models/prompt_training/qwen_lora_few/`: adaptador few-shot.
- `results/prompt_training/`: prompts guardados durante el entrenamiento, si están disponibles localmente.
- `notebooks/finetuning_prompt_comparison.ipynb`: notebook de comparación.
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
(20 %, semilla 42). Por defecto usa el fallback v3 sobre el índice local y el
prompt `prompts/primer.md`:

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

El modo `retrieved` requiere el índice `models/context_embeddings.pt` y puede
consultar la web si el resultado local no se acepta. También se puede elegir el
contexto original (`original`) o no proporcionar contexto (`none`). El script
guarda `predictions.json`, `metrics.json` (globales, respondibles y no
respondibles) y `experiment_config.json` en `results/experiments/inference/` o
en la ruta indicada con `--output-dir`. Se pueden ajustar el split, dispositivo
y límites de tokens mediante sus opciones de línea de comandos.

Los adaptadores LoRA y algunos resultados son artefactos locales; su presencia en la estructura descrita no implica que todos los modelos estén versionados en Git.

## Instalación

El proyecto utiliza **Python 3.12** y gestiona las dependencias mediante `uv`.
Consulta la [guía de inicio](getting_started.md) para preparar el entorno,
ejecutar pruebas, generar el índice de contextos y lanzar una inferencia.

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

El proyecto reúne experimentos de recuperación, generación, fine-tuning con LoRA/QLoRA y arquitecturas de agente único y multiagente. El multiagente y su comparación con el agente único están en la [guía](agents/multi-agent-ablation.md) y en el [registro de experimentos](../reports/experiments.md). Entre los resultados versionados destacan un F1 de 84.68% en la configuración Qwen2.5-7B LoRA Few + Fallback v3 + LangGraph y un Hit@5 de 97.20% para retrieval híbrido en la auditoría de 250 preguntas con contexto Gold. Son resultados de ejecuciones concretas y deben validarse con evaluaciones repetidas y un test final independiente antes de formular conclusiones generales.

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


## Resultados adicionales: modelos, retrieval y agentes

Esta sección reúne experimentos adicionales versionados en `results/`. Las cifras se presentan separadas porque no todos los experimentos comparten exactamente el mismo prompt, adaptador, configuración de retrieval o protocolo. Por tanto, las tablas no deben interpretarse como una única competición controlada entre todos los sistemas.

### Comparación de tamaños de modelo y estrategias de prompting

Comparación registrada sobre 70 preguntas de test (`results/rag_prompt_comparison_6models/summary_metrics.csv`):

| Modelo / condición | EM (%) | F1 (%) | F1 respondibles (%) | F1 no respondibles (%) |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Base | 15.71 | 31.11 | 40.33 | 0.00 |
| Qwen2.5-7B FT Zero | **78.57** | **81.86** | 78.34 | 93.75 |
| Qwen2.5-7B FT One | 58.57 | 67.28 | 65.00 | 75.00 |
| Qwen2.5-7B FT Few | 75.71 | 79.86 | 75.75 | 93.75 |
| Qwen2.5-1.5B Base | 41.43 | 45.07 | 58.43 | 0.00 |
| Qwen2.5-1.5B FT Zero | 67.14 | 75.14 | 69.63 | 93.75 |
| Qwen2.5-1.5B FT One | 68.57 | 72.96 | 68.66 | 87.50 |
| Qwen2.5-1.5B FT Few | 64.29 | 72.28 | 64.07 | 100.00 |
| Qwen3.5-9B FT Zero (QLoRA) | 77.14 | 80.89 | 75.23 | 100.00 |
| Qwen3.5-9B FT One (QLoRA) | 78.57 | 81.55 | 77.94 | 93.75 |
| Qwen3.5-9B FT Few (QLoRA) | 77.14 | 79.64 | 73.61 | 100.00 |

En esta ejecución, Qwen2.5-7B FT Zero obtiene el mayor F1 de esta comparativa (81.86%), muy cerca de Qwen3.5-9B FT One (81.55%). El resultado muestra que el tamaño del modelo por sí solo no determina el rendimiento y que la estrategia de prompting interactúa con el modelo y el fine-tuning.

El experimento de prompts orientados al razonamiento con Qwen2.5-1.5B obtuvo los siguientes resultados:

| Condición | F1 (%) |
|---|---:|
| Zero Reasoning | 71.88 |
| One Reasoning | **79.49** |
| Few Reasoning | 70.39 |

One Reasoning mejora respecto a One-shot convencional en esta ejecución. El protocolo y sus limitaciones se describen en `docs/experiments/reasoning_prompt_experiment.md`.

### Recuperación local: semantic, BM25 e híbrida

La auditoría de retrieval del 29 de octubre evalúa 250 preguntas con un contexto Gold anotado (`results/rag_audit_2026-10-29/retrieval_metrics.csv`):

| Método | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|
| Semantic | 80.40% | 89.60% | 93.20% | 96.00% |
| BM25 | 80.40% | 88.80% | 91.20% | 96.40% |
| Hybrid | **86.00%** | **95.20%** | **97.20%** | **98.00%** |

La recuperación híbrida obtiene el mejor resultado en los cuatro cortes de esta auditoría. Hit Rate mide si el ID del único contexto Gold anotado aparece entre los primeros K resultados; no representa una evaluación exhaustiva de todos los contextos que podrían aportar evidencia válida.

### Comparación de fallback v1, v2 y v3

La evaluación online compara las tres políticas sobre 70 preguntas, con 51 preguntas que tienen contexto Gold anotado (`results/retrieval_fallback_comparison_online/`):

| Métrica | v1 | v2 | v3 |
|---|---:|---:|---:|
| Coverage | 70.00% | 70.00% | **91.43%** |
| Answerable accept rate | 76.67% | 78.33% | **100.00%** |
| Unanswerable abstention rate | 70.00% | **80.00%** | 60.00% |
| False accept rate | 30.00% | **20.00%** | 40.00% |
| Gold-context match rate | 52.94% | 58.82% | **76.47%** |
| Answer-string match rate | 71.74% | 82.98% | **85.00%** |
| Mean fallback (s) | 2.972 | 3.027 | **2.226** |

v3 prioriza la cobertura: acepta todas las preguntas etiquetadas como respondibles en esta partición, pero también aumenta los falsos aceptados y reduce la abstención de preguntas no respondibles. Por ello, no es una mejora universal respecto a v2: la elección depende del equilibrio deseado entre cobertura y abstención.

El ranking local de v2 y v3 es idéntico por diseño, ya que ambas versiones comparten el mismo recuperador local. En Hit@1 obtienen 88.24%, y en Hit@3 alcanzan 94.12%, frente al 78.43% y 88.24% de v1, respectivamente.

La coincidencia exacta del ID Gold no demuestra que otro contexto sea irrelevante: puede contener evidencia válida. Del mismo modo, Answer-string match es una comprobación literal y no una medida semántica de factualidad. Los resultados web no disponen de documentos Gold equivalentes y requieren revisión independiente.

Para reproducir el análisis:

```powershell
# Evaluación offline
uv run python scripts/experiments/compare_retrieval_fallback.py --offline

# Evaluación con fallback web
uv run python scripts/experiments/compare_retrieval_fallback.py --output results/retrieval_fallback_comparison_online
```

El protocolo completo está en `docs/experiments/retrieval_quality_evaluation.md`.

### Experimentos single-agent y LangGraph

También se han registrado experimentos de generación con diferentes configuraciones de agente (`results/agents/`):

| Configuración | EM (%) | F1 (%) | F1 respondibles (%) | F1 no respondibles (%) |
|---|---:|---:|---:|---:|
| Single Agent Qwen2.5-1.5B, retrieval | 52.86 | 58.49 | 55.46 | 68.75 |
| Single Agent Qwen2.5-1.5B, sin contexto | 22.86 | 23.05 | 0.25 | 100.00 |
| Single Agent Qwen2.5-7B, retrieval | 55.71 | 62.97 | 57.55 | 81.25 |
| Qwen2.5-7B LoRA Few + Fallback v3 | 78.57 | 84.17 | 81.33 | 93.75 |
| Qwen2.5-7B LoRA Few + Fallback v3 + LangGraph | **78.57** | **84.68** | **82.00** | 93.75 |

La configuración LangGraph obtiene el mayor F1 registrado en estos experimentos (84.68%). Frente a la ejecución equivalente sin LangGraph, la diferencia es de 0.51 puntos de F1 y no debe considerarse evidencia suficiente de una mejora estadísticamente significativa. Ambas configuraciones utilizan Qwen2.5-7B, el adaptador Few-shot, Fallback v3 y 70 preguntas de test; aun así, conviene repetir la comparación con varias semillas para confirmar diferencias pequeñas.

La comparación sin contexto muestra la importancia de proporcionar evidencia para responder preguntas factuales: en ese experimento el F1 de las preguntas respondibles es prácticamente nulo, aunque el sistema identifica correctamente las preguntas no respondibles.

### Interpretación y limitaciones

- La mayoría de las comparativas de generación utilizan 70 preguntas de test. Las diferencias pequeñas pueden depender de la composición de este conjunto.
- Algunos experimentos comparten semilla y partición; reutilizar repetidamente el test para seleccionar configuraciones puede introducir sobreajuste indirecto al conjunto de evaluación.
- Las métricas de abstención dependen de que la referencia de las preguntas no respondibles sea vacía. Por ello, deben leerse junto con las métricas de preguntas respondibles y las tasas de falsos aceptados.
- Los resultados de la auditoría híbrida (250 contextos Gold), de fallback (70 preguntas) y de generación no son directamente intercambiables.
- Los experimentos piloto de ocho preguntas se consideran diagnósticos y no se mezclan con las evaluaciones de 70 preguntas.
- Para afirmar superioridad entre configuraciones se necesitan evaluaciones repetidas, un test final independiente y, preferiblemente, intervalos de confianza o pruebas estadísticas.



## Arquitectura single-agent

Se incorpora un primer baseline agentic para QA factual: un único agente recibe la pregunta, consulta el retriever configurado una vez y genera la respuesta mediante una única llamada al LLM. El retriever es una herramienta convencional, no un segundo agente. No hay delegación, comunicación entre agentes ni bucle de crítica.

- Implementación: `src/agents/single_agent.py`.
- Diseño y protocolo experimental: `docs/agents/single-agent.md`.
- Tests: `tests/test_single_agent.py`.

El agente no carga ni entrena modelos: recibe un backend de generación y un retriever por inyección de dependencias. Así podremos comparar agente único y multiagente manteniendo fijo el modelo, prompt, retrieval y conjunto de evaluación.
