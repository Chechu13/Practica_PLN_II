# Arquitectura multiagente autónoma

La implementación principal está en `src/agents/multi_agent/pipeline.py` y se ejecuta mediante `scripts/agents/run_multi_agent.py`. La orquestación usa LangGraph; cada responsabilidad es una clase de agente independiente, con instrucciones, decisiones y límites propios.

**La versión definitiva usa dos agentes, Extractor y Synthesizer.** El sistema inicial tenía los cinco que se describen abajo y sigue siendo lo que se lanza sin opciones. Se redujo en E-018 y E-019, en el [registro de experimentos](../../reports/experiments.md).

## Los cinco agentes

1. **Planner** (`PlannerAgent`): interpreta la pregunta, identifica el objetivo, las necesidades de información y la estrategia. Devuelve un plan estructurado.
2. **Step Definer** (`StepDefinerAgent`): convierte el plan en subtareas consultables, elimina duplicados y limita el número de pasos.
3. **Extractor** (`ExtractorAgent`): es un agente activo, no un simple wrapper del retriever. Decide qué consulta ejecutar, invoca `fallback_v3`, inspecciona la evidencia recuperada, evalúa si cubre la necesidad y puede reformular la consulta. Conserva IDs, fuente, puntuación y metadatos de cada evidencia.
4. **QA / Synthesizer** (`SynthesizerAgent`): integra las evidencias y redacta una respuesta concisa. Debe citar los IDs de evidencia y abstenerse si no hay soporte.
5. **Validator** (`ValidatorAgent`): comprueba las afirmaciones de la respuesta contra las evidencias y sus IDs. Puede aprobar, rechazar o solicitar consultas de seguimiento.

Los cinco agentes pueden compartir el mismo backend LLM y sus pesos; no se cargan cinco modelos en GPU. La separación está en sus roles, prompts, entradas/salidas y políticas de decisión. El orquestador mantiene el estado y controla las transiciones.

## Flujo LangGraph con cinco agentes

```mermaid
flowchart TD
    A([Pregunta]) --> B[Planner]
    B --> C[Step Definer]
    C --> D[Extractor]
    D --> E[QA / Synthesizer]
    E --> F[Validator]
    F -->|Aprobada| G([Respuesta final])
    F -->|Falta evidencia y quedan reintentos| H[Preparar consultas de seguimiento]
    H --> D
    F -->|Rechazada o límite alcanzado| I([Abstención])
```

El extractor limita las consultas por subtarea y el validador tiene un máximo configurable de reintentos. Si el validador no aprueba explícitamente la respuesta, el sistema se abstiene. El estado guarda plan, subtareas, evidencias, borrador, validación, contador de reintentos y traza.

## Versión definitiva: dos agentes

```mermaid
flowchart TD
    A([Pregunta]) --> D[Extractor]
    D --> E[QA / Synthesizer]
    E --> G([Respuesta final o abstención])
```

- `--skip-planner` quita el Planner y el Step Definer: el Extractor busca directamente la pregunta original.
- `--skip-validator` quita el Validator y su reintento: el primer borrador es la respuesta.
- `--short-synthesizer` pide la respuesta más corta y añade los 4 ejemplos del agente único.

## Instalación y ejecución

LangGraph está declarado en el extra opcional `agentic`:

```powershell
uv sync --extra agentic
```

Versión definitiva, con la configuración de E-019 (requiere CUDA):

```powershell
uv run python scripts/agents/run_multi_agent.py `
  --model Qwen/Qwen2.5-7B-Instruct `
  --load-in-4bit `
  --max-length 4096 `
  --short-synthesizer `
  --skip-planner `
  --skip-validator `
  --output-dir results/agents/two_agents_example_4bit
```

Cinco agentes, con Qwen 2.5 1.5B y fallback v3:

```powershell
uv run python scripts/agents/run_multi_agent.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --retriever fallback_v3 `
  --device cuda `
  --max-steps 3 `
  --max-extractor-queries 2 `
  --max-validation-retries 1 `
  --output-dir results/agents/multi_agent/qwen25-1p5b
```

Con adaptador:

```powershell
uv run python scripts/agents/run_multi_agent.py `
  --model Qwen/Qwen3.5-9B `
  --adapter models/finetuning/RUTA_DEL_ADAPTADOR `
  --retriever fallback_v3 `
  --device cuda `
  --output-dir results/agents/multi_agent/qwen35-9b
```

El índice local debe existir previamente en `models/context_embeddings.pt`, o se debe indicar otro con `--context-index`.

## Salidas

- `predictions.json`: pregunta, referencia, respuesta, evidencias, validación, latencia, tokens, llamadas y traza de cada agente. `predictions.jsonl` guarda lo mismo pregunta a pregunta, por si la ejecución se corta.
- `metrics.json`: EM y F1, abstención, coste y fallos de la búsqueda web.
- `experiment_config.json`: configuración y tamaño de los splits.

Las predicciones contienen textos de páginas web de terceros. Git ignora las nuevas dentro de `results/agents/`; en otra carpeta habría que excluirlas a mano.

## Consideraciones experimentales

- El mismo LLM se comparte para controlar memoria y hacer viable el experimento en una GPU de consumo. Cada agente sigue siendo una unidad lógica autónoma, aunque no un modelo independiente.
- Las puntuaciones de fallback v3 no son probabilidades calibradas. El Validator no debe tratar el score como una garantía de veracidad.
- El Validator también es un LLM: la aprobación no es una prueba formal. Las trazas y los errores deben revisarse.
- Los bucles están acotados para evitar ciclos y costes sin límite.
- En test no hay diferencia clara entre los dos agentes y el agente único, que es más barato. Los resultados y sus limitaciones están en el [registro de experimentos](../../reports/experiments.md).
- `run_multi_agent_ablation.py` es el prototipo anterior de llamadas por rol y no representa la arquitectura autónoma actual. Para evaluar el pipeline, usar `run_multi_agent.py`.
