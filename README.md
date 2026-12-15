# Generación de respuestas fundamentadas — PLN II

## Descripción

Práctica de respuesta factual concisa en inglés. Se comparan modelos y
estrategias con y sin retrieval de párrafos de Wikipedia, generación con
distintas familias de modelos y flujos agénticos. El sistema debe abstenerse
cuando no hay evidencia suficiente.

**Autores:** Jesús Humanes Cuadrado y David Hernández Esteban.

El código se organiza en `src/` (componentes), `scripts/` (experimentos),
`data/`, `models/`, `prompts/`, `results/` y `tests/`. El [índice de
documentación](docs/index.md) enlaza las guías, protocolos y análisis ampliados.

## Instalación

Requiere Python 3.12 y [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Chechu13/Practica_PLN_II.git
cd Practica_PLN_II
uv sync
```

Para ejecutar las pruebas: `uv sync --extra test --extra quality` y
`uv run pytest`. La [guía de inicio](docs/getting_started.md) explica cómo
generar el índice local y ejecutar inferencia.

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

| Enfoque | Resultado representativo |
|---|---|
| Transformers propios y modelo Hugging Face | Decoder y encoder-decoder: EM/F1 22,86/22,86. Hugging Face: 45,71/46,57. |
| Modelos base con contexto/fallback | Qwen base: F1 30,85 con contexto y 36,87 con fallback. Fine-tuned: 75,35 y 73,96. |
| Prompting zero/one/few con LoRA | Qwen2.5-7B: F1 81,86 / 67,28 / 79,86; Qwen2.5-1.5B: mejor 75,14. Qwen3.5-9B QLoRA: mejor 81,55. |
| Fine-tuning GRPO y GRPO-RAG | Qwen2.5-1.5B: F1 9,47 sin retrieval y 49,56 con RAG. |
| Prompts de razonamiento | Qwen2.5-1.5B: F1 71,88 (zero), 79,49 (one) y 70,39 (few). |
| Gemma 4 E4B base y QLoRA | F1 20,15 y 18,89, respectivamente. |
| Retrieval semántico, BM25 e híbrido | Hit@5: 93,20%, 91,20% y 97,20%, respectivamente, en la auditoría de 250 preguntas con Gold. |
| Fallback local/web v1, v2 y v3 | Cobertura: 70%, 70% y 91,43%; falsos aceptados: 30%, 20% y 40%. v3 prioriza cobertura; v2 tuvo menos falsos aceptados en esa evaluación. |
| Agente único y LangGraph | Single-agent Qwen2.5-7B con retrieval: F1 62,97. Qwen2.5-7B LoRA few + fallback v3 + LangGraph: F1 84,68; single-agent sin contexto: 23,05. |

El mayor F1 registrado en estas tablas no demuestra superioridad general. En
particular, la diferencia de 0,51 puntos entre las configuraciones con y sin
LangGraph no prueba significación estadística. En la comparación de prompting
Qwen2.5-7B, LoRA few obtuvo la menor latencia media (0,329 s) y LoRA zero el
mayor F1; la elección depende de si se prioriza eficiencia o calidad observada.

El [resumen ampliado](docs/project_overview.md) conserva análisis y resultados
por experimento. Las guías de [fine-tuning](docs/finetuning.md),
[retrieval/fallback](docs/experiments/retrieval_quality_evaluation.md) y
[agentes](docs/agents/single-agent.md) describen cómo reproducir cada propuesta.
