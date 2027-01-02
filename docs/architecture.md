# Arquitectura y flujo de datos

El repositorio contiene experimentos de respuesta factual, retrieval y
fine-tuning; no existe un único comando que ejecute todos los flujos. Los
scripts de `scripts/` son los puntos de entrada de los experimentos. `main.py`
es una consola para hacer preguntas a uno de los cuatro sistemas ya evaluados.

## Datos y preprocesamiento

Los datos principales están en JSON:

- `data/questions_train.json` contiene objetos con `question`, `answer` y
  `context`. `answer` y `context` pueden ser `null`.
- `data/contexts.json` contiene objetos con `id`, `title` y `text`.

`src/preprocess/preprocess.py` carga y limpia los textos. Cuando recibe ambos
archivos, asocia el valor de `context` de cada pregunta con el `id` del archivo
de contextos. Si no encuentra un contexto, el texto queda vacío. También
calcula indicadores de presencia de respuesta y contexto.

## Índice y recuperación

`scripts/create_context_embeddings.py` construye un índice con los contextos y
sus embeddings. Por defecto lee `data/contexts.json`, usa
`sentence-transformers/multi-qa-MiniLM-L6-cos-v1` y guarda el índice en
`models/context_embeddings.pt`.

El recuperador local calcula similitud semántica y puede añadir un bonus
léxico. Sus scores son señales de ranking, no probabilidades. El repositorio
mantiene distintas variantes de retrieval y fallback; el protocolo comparativo
está en
[Evaluación de retrieval y fallback](experiments/retrieval_quality_evaluation.md).

En `scripts/experiments/infer_and_evaluate.py`, el modo `retrieved` usa el
fallback v3: primero intenta aceptar el resultado local y, si no supera los
criterios configurados, puede consultar la web y comparar candidatos. Por eso
este modo puede requerir acceso a la red. Los modos `original` y `none` usan,
respectivamente, el contexto asociado en el dataset o ningún contexto.

## Generación y evaluación

El script `scripts/experiments/infer_and_evaluate.py` prepara los datos,
selecciona el split de test, carga el modelo y el prompt, genera una predicción
por pregunta y guarda las métricas y la configuración de ejecución. Su split
predeterminado es del 20 % con semilla 42; sus opciones permiten cambiar el
tamaño, la semilla, el modelo, el contexto y los límites de generación.

`src/evaluate.py` implementa las métricas generales EM, F1, BLEU-1 y ROUGE-1.
Otros experimentos pueden calcular métricas adicionales o específicas de
retrieval. Los detalles del pipeline supervisado se encuentran en
[Fine-tuning](finetuning.md).

## Código y artefactos

- `src/` contiene módulos de preprocesamiento, retrieval, evaluación, modelos,
  agentes y entrenamiento.
- `scripts/` contiene puntos de entrada para experimentos, entrenamiento,
  evaluación y generación del índice.
- `prompts/` contiene plantillas de instrucciones.
- `models/` contiene índices, adaptadores y otros artefactos de modelos.
- `results/` contiene predicciones, métricas, configuraciones e informes de
  ejecuciones.
- `tests/` contiene pruebas automatizadas; su alcance está descrito en
  [Pruebas y calidad](testing_guide.md).
