# Generación de respuestas fundamentadas — PLN II

Práctica obligatoria evaluable de Procesamiento del Lenguaje Natural II,
Grado en Inteligencia Artificial, Universidad Rey Juan Carlos.

## Descripción

Se comparan enfoques para responder de forma factual y concisa a preguntas en
inglés usando modelos de lenguaje y párrafos de Wikipedia. El corpus facilitado
para la práctica es una variante de SQuAD v2. El sistema debe abstenerse cuando
no dispone de evidencia suficiente.

La alternativa elegida es Qwen3.5-9B con QLoRA y recuperación local:
[por qué y con qué límites](#alternativa-elegida).

**Autores:** Jesús Humanes Cuadrado y David Hernández Esteban.

| Carpeta | Contenido |
|---|---|
| `src/` | Componentes: modelos propios, preprocesado, recuperación, agentes, entrenamiento y métricas |
| `scripts/` | Entrenamiento, evaluación y comparación de los sistemas |
| `prompts/`, `configs/` | Plantillas de prompt y configuración de modelos y experimentos |
| `data/`, `models/` | Preguntas y contextos; índice de contextos y adaptadores |
| `notebooks/` | Análisis de los datos y comparaciones de modelos |
| `results/`, `reports/` | Métricas y predicciones; registro de experimentos de los agentes |
| `docs/`, `tests/` | [Guías y protocolos](docs/index.md); pruebas automáticas |

## Instalación

Requiere Python 3.12 y [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Chechu13/Practica_PLN_II.git
cd Practica_PLN_II
uv sync --extra agentic --extra test
```

El extra `agentic` instala LangGraph, que usan los agentes, y `test`, pytest.

La [guía de inicio](docs/getting_started.md) explica cómo preparar el entorno
y generar el índice local.

## Ejecución

**Preguntar a un sistema**, con menú o con una sola pregunta (en inglés):

```bash
uv run python main.py
uv run python main.py --system 2 --question "Which studio developed Baldur's Gate 3?"
```

| Opción | Sistema | Recuperación | Resultado |
|---|---|---|---|
| 1 | Agente único, Qwen2.5-7B, 4 ejemplos | `fallback_v3` (local y web) | E-001 y E-009 en [Agentes](#agentes-uno-dos-y-cinco) |
| 2 | Dos agentes (Extractor y Synthesizer), Qwen2.5-7B | `fallback_v3` (local y web) | E-019 en [Agentes](#agentes-uno-dos-y-cinco) |
| 3 | Agente único, Qwen3.5-9B con QLoRA, 4 ejemplos | `fallback_v3` (local y web) | Nota ‡ de [Generación](#generación-de-respuestas) |
| 4 | Qwen3.5-9B con QLoRA, sin ejemplos | `local_v2` (solo local) | Fila ‡ de [Generación](#generación-de-respuestas) |

Requiere una GPU con CUDA: los cuatro se cargan en 4 bits. La primera vez se
descarga el modelo base: unos 15 GB en las opciones 1 y 2, y 19 GB en las 3 y 4.
Las opciones 1 a 3 necesitan conexión para buscar en la web. Las respuestas pueden
variar respecto a la evaluación: la web es en vivo y la opción 3 se evaluó con un
script que aún no cargaba en 4 bits.

Ejecuta los comandos desde la raíz del repositorio. Las pruebas no necesitan GPU:

```bash
uv run pytest
```

**Ejecutar los agentes** (en 4 bits, requiere CUDA; busca en la web en vivo).

Versión definitiva del multiagente, con dos agentes: Extractor y Synthesizer.
Sin `--short-synthesizer`, `--skip-planner` ni `--skip-validator` se lanza el
sistema inicial de cinco agentes.

```powershell
uv run python scripts/agents/run_multi_agent.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --load-in-4bit `
  --max-length 4096 `
  --short-synthesizer `
  --skip-planner `
  --skip-validator `
  --output-dir results/agents/readme_two_agents_4bit
```

Agente único, con el que se compara:

```powershell
uv run python scripts/agents/run_single_agent.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --load-in-4bit `
  --retriever fallback_v3 `
  --prompt-mode few-shot `
  --max-length 3072 `
  --max-new-tokens 320 `
  --output-dir results/agents/readme_single_agent_4bit
```

Los dos evalúan las 70 preguntas de test. Para una prueba corta,
`--pilot-train-examples 5` evalúa solo 5 preguntas de train en lugar de test. En
Windows, si rediriges la salida a un archivo, ejecuta antes `$env:PYTHONUTF8 = "1"`.

El resto de comandos está en las guías:

| Para | Guía |
|---|---|
| Generar el índice de contextos y evaluar un modelo con o sin recuperación | [Inicio rápido](docs/getting_started.md) |
| Entrenar con LoRA, QLoRA, GRPO y GRPO-RAG, y comparar estrategias RAG | [Fine-tuning](docs/finetuning.md) |
| Comparar prompts de razonamiento | [Prompts de razonamiento](docs/experiments/reasoning_prompt_experiment.md) |
| Comparar recuperación y fallback, con y sin web | [Recuperación](docs/experiments/retrieval_quality_evaluation.md) |
| Agente único, también con LangGraph y adaptador LoRA | [Agente único](docs/agents/single-agent.md) |
| Multiagente y sus opciones | [Multiagente](docs/agents/multi-agent-ablation.md) |

## Experimentos

### Datos y evaluación

El corpus contiene **350 preguntas** y **20.233 contextos**; 50 preguntas no
tienen respuesta y 100 no indican su contexto. El análisis está en el
[notebook de datos](notebooks/exploratory_data_analysis.ipynb).

Los datos se separan en 280 preguntas de train y 70 de test (80/20, semilla 42),
con dos particiones distintas:

| Partición de test | Respondibles | No respondibles | Dónde se usa |
|---|---:|---:|---|
| Principal | 54 | 16 | Todos los resultados, salvo los de la fila siguiente |
| Estratificada | 60 | 10 | Gemma 4 E4B y comparación de fallback |

La comparación de recuperación usa las 250 preguntas con contexto anotado.

| Métrica | Qué mide | Límite |
|---|---|---|
| EM | Respuesta igual a la referencia, tras normalizar | Falla si es correcta con otra redacción |
| F1 | Palabras en común con la referencia | No comprueba que el contenido sea cierto |
| Hit@K | Si el contexto anotado está entre los K primeros | Solo hay uno anotado; otro también puede servir |
| MRR | En qué posición aparece ese contexto | El mismo que Hit@K |
| Cobertura | Preguntas en las que el sistema no se abstiene | No dice si acierta |
| Abstención correcta | No respondibles en las que se abstiene | Abstenerse siempre da el máximo |
| Falsos aceptados | No respondibles que acepta | Hay pocas: una pregunta cambia mucho el porcentaje |
| Latencia y llamadas al modelo | Coste por pregunta | La latencia depende del equipo y de la red |

### Propuestas y resultados

Los Transformers propios están en `src/models/`; LoRA, QLoRA y GRPO, en
`src/training/` y `scripts/`; la recuperación, en `src/retrieval/`; y los agentes,
en `src/agents/` y `scripts/agents/`. Las métricas van en porcentaje.

#### Generación de respuestas

Resultados representativos de cada enfoque, no una clasificación: cambian el
prompt, la recuperación y los límites de tokens. Además, las 70 preguntas de test
se han usado para comparar muchas configuraciones, así que las cifras más altas
pueden ser optimistas.

| Enfoque | EM | F1 |
|---|---:|---:|
| Decoder propio † | 22,86 | 22,86 |
| Encoder-decoder propio † | 22,86 | 22,86 |
| Qwen2.5-7B con LoRA y fallback (referencia Hugging Face) | 45,71 | 46,57 |
| Qwen2.5-7B sin ajustar: contexto / fallback | 15,71 / 18,57 | 30,85 / 36,87 |
| Qwen2.5-7B con LoRA: contexto / fallback | 71,43 / 68,57 | 75,35 / 73,96 |
| Qwen2.5-7B con LoRA: zero / one / few | 78,57 / 58,57 / 75,71 | 81,86 / 67,28 / 79,86 |
| Qwen2.5-1.5B con LoRA zero | 67,14 | 75,14 |
| Qwen2.5-1.5B con LoRA one y prompt de razonamiento | 71,43 | 79,49 |
| Qwen2.5-1.5B: GRPO / GRPO-RAG | 0,00 / 45,71 | 9,47 / 49,56 |
| Qwen3.5-9B con QLoRA one | 78,57 | 81,55 |
| Qwen3.5-9B con QLoRA y recuperación `local_v2` ‡ | 81,43 | 84,26 |
| Gemma 4 E4B: sin ajustar / con QLoRA (partición estratificada) | 54,29* / 78,57 | 59,81* / 84,10 |
| Agente único, Qwen2.5-1.5B sin contexto † | 22,86 | 23,05 |
| Agente único, Qwen2.5-7B: prompt sin ejemplos y 512 tokens de entrada | 55,71 | 62,97 |
| Agente único con LangGraph, Qwen2.5-7B con LoRA few y fallback v3 | 78,57 | 84,68 |

† 22,86 de EM es lo que obtiene un sistema que siempre se abstiene: acierta las 16
no respondibles de 70. Estos tres no aciertan ninguna respondible.

‡ Con el script del agente único, 4 ejemplos y 2.048 tokens de entrada en lugar de
512, el mismo adaptador da 75,71 / 77,44 con `local_v2` y 78,57 / 82,35 con
`fallback_v3`.

\* Provisional: 17 de las 70 respuestas se guardaron sin marca de fin. El extractor
pudo perder la respuesta y dejar solo texto posterior, así que no se sabe si lo
guardado es la respuesta: el EM estaría entre 50,00, si las 17 fueran fallos, y
74,29, si fueran aciertos. Aparte, el modelo escribe a veces `<empty>`: si cuenta
como abstención, el EM es 62,86. Con los dos supuestos a la vez, el máximo sería
82,86, por encima del modelo ajustado, así que estos datos no permiten decir cuánto
mejora el ajuste. Las cifras son un
[recálculo](reports/experiments.md#e-020-recálculo-de-gemma-4-e4b): las publicadas
antes (EM de 4,29 y 0,00) tenían un fallo al extraer la respuesta.

En la comparación de Qwen2.5-7B, LoRA zero obtuvo el mayor F1 y few fue la más
rápida: 1,80 s de media zero, 0,42 s one y 0,33 s few. LangGraph obtuvo un F1 de
84,68 frente a 84,17 sin él, una diferencia demasiado pequeña para hablar de mejora.

#### Agentes: uno, dos y cinco

Qwen2.5-7B sin adaptador, en 4 bits, sobre la partición principal. El sistema
inicial tiene cinco agentes: el Planner planifica, el Step Definer divide el plan
en pasos, el Extractor busca y elige la evidencia, el Synthesizer redacta la
respuesta y el Validator la comprueba. La versión definitiva conserva el Extractor
y el Synthesizer.

| ID | Sistema | EM | F1 | Llamadas por pregunta | Latencia media |
|---|---|---:|---:|---:|---:|
| E-001 | Agente único, 2.048 tokens de entrada | 80,00 | 84,57 | 0,84 | 2,56 s |
| E-009 | Agente único, 3.072 tokens de entrada | 74,29 | 79,76 | 0,84 | 1,63 s |
| E-002 | Cinco agentes, versión inicial | 52,86 | 61,72 | 5,21 | 13,18 s |
| E-008 | Cinco agentes, respuestas cortas | 64,29 | 68,05 | 5,34 | 13,91 s |
| E-019 | **Dos agentes, versión definitiva del multiagente** | 72,86 | 79,26 | 2,00 | 4,98 s |

**Qué se quitó.** De tres cambios probados en train en el flujo de cinco agentes,
solo se mantuvo saltarse el Step Definer cuando el plan tiene un paso: da las
mismas respuestas con menos llamadas. Después se quitaron Planner, Step Definer y
Validator, con un criterio fijado antes de medir. En 140 preguntas de train:

| Sistema | Aciertos | Falsos aceptados (de 34) | Llamadas |
|---|---:|---:|---:|
| Cinco agentes (E-012) | 91 | 2 | 622 |
| Dos agentes, calculado con las respuestas de E-018 | 99 | 2 | 289 |
| Agente único (E-013) | 99 | 4 | 120 |

**Lectura.**
- **Dos agentes frente al agente único:** no hay diferencia clara, ni en test con
  E-009 (-1,43 puntos de EM; IC 95 % de -12,86 a 10,00) ni en train (0,00; de -5,00
  a 5,00). Eso no demuestra que acierten lo mismo. Frente a E-001, los dos agentes
  quedan 7,14 puntos por debajo.
- **E-001 frente a E-009:** el agente único baja de 80,00 a 74,29 con otro límite
  de entrada, otro commit y otras búsquedas web. Los intervalos no recogen esa
  variación entre ejecuciones.
- **Dos agentes frente a cinco:** la mejora de EM es clara en train (+5,71; IC 95 %
  de 0,71 a 11,43) y no concluyente en test (+8,57; de -2,86 a 20,00). La de train
  puede ser optimista: las preguntas ya se habían usado, se elige la mejor de dos
  versiones y, antes de fijar el criterio, ya se sabía que quitar solo el Validator
  daba 99 aciertos.
- **Coste:** los dos agentes hacen 2,4 veces las llamadas del agente único (E-009) y
  tienen unas 3 veces su latencia media (4,2 sin contar la red).
- **Test reutilizado y web en vivo:** cada pasada pudo recibir resultados web
  distintos, y parte de las diferencias puede venir de ahí.

**Otros modelos base.** En las mismas 140 preguntas de train (E-012 a E-017) se
probaron Qwen3.5-9B y Gemma 4 12B. En el multiagente, los dos quedan a -3,77 puntos
de EM de Qwen2.5-7B en las respondibles, con intervalos del 97,5 % que incluyen el
0 (de -16,04 a 7,55 y de -15,09 a 7,55). Ninguno cumplió el criterio fijado, así que
se mantiene Qwen2.5-7B en los agentes; no se ha demostrado que sean peores.

La configuración, los intervalos y las limitaciones están en el
[registro de experimentos](reports/experiments.md).

#### Recuperación y fallback

Sobre las 250 preguntas con contexto anotado:

| Recuperación | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---:|---:|---:|---:|
| Semántica | 80,40 | 93,20 | 96,00 | 85,60 |
| BM25 | 80,40 | 91,20 | 96,40 | 85,42 |
| Híbrida | **86,00** | **97,20** | **98,00** | **90,67** |

El fallback decide si acepta el contexto local, busca en la web o se abstiene.
Sobre la partición estratificada:

| Fallback | Cobertura | Respondibles aceptadas | Abstención correcta | Falsos aceptados |
|---|---:|---:|---:|---:|
| v1 | 49 de 70 (70,00) | 46 de 60 (76,67) | 7 de 10 | 3 de 10 |
| v2 | 49 de 70 (70,00) | 47 de 60 (78,33) | 8 de 10 | 2 de 10 |
| v3 | 64 de 70 (91,43) | 60 de 60 (100,00) | 6 de 10 | 4 de 10 |

v3 acepta todas las respondibles, pero también más no respondibles. Con solo 10, la
diferencia entre v2 y v3 son 2 preguntas: no basta para ordenar las versiones por
falsos aceptados.

#### Alternativa elegida

**Qwen3.5-9B con QLoRA y recuperación `local_v2`** (`uv run python main.py --system 4`).
Su código está en `src/training/finetuning.py` y `src/retrieval/v2/`.

- **Por qué:** da el EM más alto registrado en las 70 preguntas de test (81,43, con un
  F1 de 84,26) sin depender de la web en vivo, así que sus contextos no cambian de una
  ejecución a otra. Se abstiene en las 16 no respondibles, igual que E-001.
- **Coste:** una llamada al modelo por pregunta y 0,80 s de media para generar, sin la
  recuperación; no es comparable con la latencia de los agentes, que la incluye.
- **Frente a qué:** el agente único con Qwen2.5-7B no necesita entrenamiento y puede
  buscar en la web, pero dio 80,00 / 84,57 (EM / F1) en E-001 y 74,29 / 79,76 en
  E-009. Los dos agentes dieron 72,86 / 79,26 (E-019).
- **Límites del resultado:** es una sola pasada sobre un
  [test ya reutilizado](#generación-de-respuestas), así que puede ser optimista. Acierta
  57 de 70 preguntas, solo una más que E-001, que tiene un F1 algo mayor. Con 4 ejemplos
  y 2.048 tokens de entrada, el EM del mismo adaptador baja a 75,71.
- **Límites de uso:** necesita entrenamiento (el adaptador está en el repositorio) y
  descargar unos 19 GB, y solo responde con los contextos locales. Se evaluó justo
  después de entrenar; `main.py` recarga el adaptador y alguna respuesta puede cambiar.

La elegimos por dar un acierto similar o mayor sin depender de la web; no se ha
demostrado que sea la mejor.

#### Fuentes

[Modelos y prompts](results/rag_prompt_comparison_6models/summary_metrics.csv),
[contexto y fallback](results/comparison_2x2/comparison_metrics.json),
[decoder](results/custom_decoder_predictions.json),
[encoder-decoder](results/encoder_decoder_metrics.json),
[referencia Hugging Face](results/huggingface_metrics.json),
[Qwen3.5-9B con `local_v2`](results/finetuning/qwen35-9b-rag-local_v2/metrics.json),
[Gemma 4](results/gemma4_comparison/gemma4_e4b/corrected/metrics.json),
[agentes](results/agents/),
[recuperación](results/rag_audit_2026-10-29/retrieval_metrics.csv) y
[fallback](results/retrieval_fallback_comparison_online/fallback_metrics.json).
El [resumen ampliado](docs/project_overview.md) conserva el análisis de los
experimentos anteriores a los agentes.
