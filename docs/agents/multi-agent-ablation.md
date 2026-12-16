# Experimento multiagente

El runner `scripts/agents/run_multi_agent_ablation.py` compara cinco configuraciones sobre el mismo split de test, modelo, adaptador, prompt y retriever.

## Roles

1. **Planner**: interpreta la pregunta y produce un objetivo y una estrategia en JSON. No responde.
2. **Step Definer**: transforma el objetivo en hasta `--max-steps` consultas de recuperación. Si se desactiva, se recupera directamente con la pregunta original.
3. **Extractor**: ejecuta el retriever configurado para cada consulta, elimina contextos duplicados y reúne las evidencias con sus metadatos.
4. **QA / Synthesizer**: responde únicamente a partir de las evidencias reunidas. Si no hay evidencia, se abstiene.
5. **Validator**: comprueba si la respuesta está respaldada por la evidencia. Si no la aprueba, puede solicitar una recuperación adicional y una nueva síntesis. Si no obtiene aprobación explícita, el sistema se abstiene.

El script usa un único modelo compartido; cada rol es una llamada con instrucciones especializadas, no un modelo distinto. El orquestador es código Python convencional.

## Las cinco variantes

| Variante | Planner | Step Definer | Extractor | Synthesizer | Validator |
|---|---|---|---|---|---|
| `rag_baseline` | — | — | Una consulta | Sí | — |
| `multi_no_validator` | Sí | Sí | Varias consultas | Sí | — |
| `multi_full` | Sí | Sí | Varias consultas + posible reintento | Sí | Sí |
| `multi_no_planner` | Desactivado | Sí, con objetivo fijo | Varias consultas | Sí | Sí |
| `multi_no_step_definer` | Sí | Desactivado | Pregunta original | Sí | Sí |

La comparación es una ablación: permite estimar qué cambia al retirar un componente. No demuestra por sí sola causalidad perfecta, porque la salida generativa puede variar entre llamadas; conviene repetir con varias semillas y reportar media/desviación.

## Ejecución

Primero debe existir el índice de embeddings:

```powershell
uv run python scripts/agents/run_multi_agent_ablation.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --retriever fallback_v3 `
  --prompt-mode zero-shot `
  --seed 42 `
  --device cuda `
  --output-dir results/agents/multi_agent_ablation/qwen25-1p5b
```

Con adaptador:

```powershell
uv run python scripts/agents/run_multi_agent_ablation.py `
  --model Qwen/Qwen3.5-9B `
  --adapter models/finetuning/qwen35-9b-rag-fallback_v3 `
  --retriever fallback_v3 `
  --prompt-mode zero-shot `
  --seed 42 `
  --device cuda `
  --output-dir results/agents/multi_agent_ablation/qwen35-9b-fallbackv3
```

Para ejecutar solo algunas variantes:

```powershell
uv run python scripts/agents/run_multi_agent_ablation.py --variants rag_baseline multi_full
```

## Resultados

Se crea una carpeta por variante con:

- `predictions.json`: referencia, predicción, latencia y traza de agentes por pregunta.
- `metrics.json`: EM/F1/BLEU/ROUGE globales, para preguntas respondibles y no respondibles.
- En la raíz, `summary.json` y `experiment_config.json`.

`--max-steps` limita el número de consultas propuestas por el Step Definer. `--max-retries` limita las recuperaciones adicionales del Validator. Para controlar coste y latencia, se recomienda empezar con 2 o 3 pasos y un único reintento.

## Limitaciones de la primera versión

- Planner, Step Definer, Synthesizer y Validator son llamadas al mismo LLM, con prompts distintos.
- El Extractor es una herramienta de recuperación, no un LLM independiente.
- El Validator también es un LLM: su aprobación no equivale a una verificación externa formal. Hay que analizar errores y trazas, no solo su booleano.
- Las consultas múltiples y la validación aumentan el número de llamadas y el coste.
- El baseline se incluye como referencia, pero no es multiagente.
