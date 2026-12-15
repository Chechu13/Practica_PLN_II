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

### Propuestas y mejores resultados registrados

El código de los Transformers propios está en `src/modelos/`; los modelos,
LoRA/QLoRA y GRPO en `src/training/` y `scripts/`; retrieval en `src/retrieval/`;
los agentes en `src/agents/` y `scripts/agents/`; y las plantillas en `prompts/`.

Las puntuaciones corresponden a protocolos distintos. Para fallback no hay
una única mejor versión: la cobertura y la abstención representan objetivos en
tensión. EM, F1, Hit@5 y cobertura se expresan en porcentaje.

| Enfoque | Mejor instancia registrada | Puntuación |
|---|---|---|
| Transformers propios | Decoder y encoder-decoder | Ambos: EM/F1 22,86/22,86 |
| Base Qwen con retrieval | Qwen base + fallback | F1 36,87 |
| Fine-tuning supervisado | Qwen fine-tuned + contexto | EM 71,43; F1 75,35 |
| Prompting con LoRA/QLoRA | Qwen2.5-7B LoRA zero | EM 78,57; F1 81,86 |
| Comparación de tamaños | Qwen3.5-9B QLoRA one | F1 81,55; Qwen2.5-1.5B LoRA zero: 75,14 |
| GRPO / GRPO-RAG | Qwen2.5-1.5B GRPO-RAG | F1 49,56; GRPO sin retrieval: 9,47 |
| Prompt de razonamiento | Qwen2.5-1.5B one reasoning | F1 79,49 |
| Gemma 4 E4B | Modelo base | F1 20,15 (fine-tuned: 18,89) |
| Sin contexto | Single-agent Qwen2.5-1.5B | F1 23,05 |
| Retrieval | Método híbrido | Hit@5 97,20% (250 preguntas con Gold) |
| Fallback local/web | v3 para cobertura; v2 para abstención | v3: cobertura 91,43%, falsos aceptados 40%; v2: cobertura 70%, falsos aceptados 20% |
| Agentes | Qwen2.5-7B LoRA few + fallback v3 + LangGraph | EM 78,57; F1 84,68 (sin LangGraph: F1 84,17) |
| Eficiencia de prompting | Qwen2.5-7B LoRA few | Latencia media 0,329 s |

El mayor F1 registrado en estas tablas no demuestra superioridad general. En
particular, la diferencia de 0,51 puntos entre las configuraciones con y sin
LangGraph no prueba significación estadística. En la comparación de prompting
Qwen2.5-7B, LoRA few obtuvo la menor latencia media y LoRA zero el mayor F1;
la elección depende de si se prioriza eficiencia o calidad observada.

El [resumen ampliado](docs/project_overview.md) conserva análisis y resultados
por experimento. Las guías de [fine-tuning](docs/finetuning.md),
[retrieval/fallback](docs/experiments/retrieval_quality_evaluation.md) y
[agentes](docs/agents/single-agent.md) describen cómo reproducir cada propuesta.
