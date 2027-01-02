# Protocolo de evaluación de retrieval y fallback

## Objetivo

Comparar las versiones v1, v2 y v3 con las mismas preguntas, partición y corpus.
El evaluador separa la calidad del ranking local de las decisiones del fallback
y de las consultas web.

## Ejecución

Modo offline, recomendado como primera ejecución reproducible:

```powershell
uv run python scripts/experiments/compare_retrieval_fallback.py --offline --output results/retrieval_fallback_comparison_offline
```

Modo online, que ejecuta la búsqueda web de cada fallback:

```powershell
uv run python scripts/experiments/compare_retrieval_fallback.py --output results/retrieval_fallback_comparison_online
```

Parámetros principales:

- --questions, --contexts: rutas del dataset.
- --v1-index, --v2-index: índices locales usados por cada familia de retrieval.
- --test-size, --seed: partición estratificada común.
- --device: auto, cpu o cuda.
- --threshold, --margin: overrides compartidos de aceptación local.
- --min-score: umbral de selección de v3.
- --offline: desactiva consultas web.
- --output: carpeta de resultados.

## Métricas de ranking local

Las preguntas con un context_id anotado se evalúan contra ese único contexto Gold:

- **Hit Rate@K:** proporción de preguntas cuyo contexto Gold aparece en los K primeros.
- **Recall@K:** igual a Hit Rate@K en este dataset porque solo hay una etiqueta relevante por pregunta.
- **Precision@K:** 1/K si el contexto Gold aparece entre los K primeros, 0 en otro caso.
- **MRR:** inversa de la posición del primer contexto Gold.
- **nDCG@K:** ganancia descontada según la posición del contexto Gold.

También se calcula **Answer-string Hit Rate@K**, que comprueba si la respuesta de referencia aparece literalmente en alguno de los contextos top-K tras normalizar mayúsculas y puntuación. Es una heurística conservadora: no reconoce sinónimos, alias ni paráfrasis y no debe interpretarse como relevancia semántica.

## Métricas del fallback

- **Coverage:** proporción total de preguntas en las que se acepta un contexto.
- **Answerable accept rate:** proporción de preguntas respondibles aceptadas.
- **Unanswerable abstention rate:** proporción de preguntas no respondibles rechazadas.
- **False accept rate:** proporción de preguntas no respondibles que reciben contexto.
- **Accepted precision proxy:** fracción de aceptaciones que corresponden a preguntas marcadas como respondibles. No mide factualidad ni relevancia del contexto.
- **Gold-context match rate:** fracción de preguntas con Gold cuyo contexto final tiene exactamente el mismo ID anotado.
- **Answer-string match rate:** presencia literal de la respuesta en el contexto final aceptado.
- **Mean retrieval/fallback seconds:** latencia media de búsqueda local y del proceso completo de fallback.

## Interpretación y limitaciones

1. El dataset proporciona como máximo un contexto Gold por pregunta. Otro contexto distinto puede ser igualmente válido; por eso un fallo de coincidencia de ID no demuestra que el resultado sea irrelevante.
2. La coincidencia literal de la respuesta puede producir falsos negativos por alias, variaciones morfológicas o paráfrasis.
3. Las preguntas respondibles sin contexto Gold no pueden evaluarse con las métricas de ranking contra Gold. La comprobación literal de respuesta es solo una señal auxiliar.
4. Los resultados web no tienen etiquetas Gold de documento. El score semántico y la aceptación del proveedor no demuestran que la página respalde la respuesta.
5. El modo online depende de la disponibilidad y variabilidad del proveedor de búsqueda; comparar ejecuciones en momentos distintos no garantiza resultados idénticos.
6. v3 utiliza el mismo ContextRetriever local que v2. Por diseño, el ranking local de v2 y v3 debe ser idéntico; las diferencias end-to-end proceden de su política de aceptación y fallback.
7. Los scores de Bi-Encoder, Cross-Encoder y web no son probabilidades calibradas y no deben compararse entre versiones sin una calibración específica.

## Archivos de salida

- predictions.json: detalle por pregunta y versión.
- retrieval_metrics.csv/json: métricas de ranking y coincidencia literal top-K.
- fallback_metrics.csv/json: métricas de aceptación, abstención, evidencia y latencia.
- per_question.csv: tabla plana para análisis manual.
- report.md: informe resumido.
- run_config.json: parámetros de la ejecución.
