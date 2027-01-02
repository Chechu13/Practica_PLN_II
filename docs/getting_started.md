# Inicio rápido

## Requisitos

- Python 3.12, requerido por `pyproject.toml`.
- `uv`, para sincronizar las dependencias y ejecutar comandos en el entorno del
  proyecto.
- Acceso a los modelos de Hugging Face que se usen, salvo que ya estén
  disponibles en la caché local.

Clona el repositorio y ejecuta los comandos desde su raíz:

```bash
git clone https://github.com/Chechu13/Practica_PLN_II.git
cd Practica_PLN_II
```

La configuración de `pyproject.toml` selecciona el índice PyTorch `cu128` para
`torch` y `torchvision`; disponer de una GPU compatible depende del equipo.

## Preparar el entorno

Instala las dependencias principales:

```bash
uv sync
```

Para ejecutar pruebas y herramientas de análisis estático, instala además los
grupos opcionales correspondientes:

```bash
uv sync --extra test --extra quality --extra agentic
uv run pytest
```

Los detalles y el alcance de las pruebas están en
[testing_guide.md](testing_guide.md).
El extra `agentic` se utiliza para los experimentos basados en LangGraph:

```bash
uv sync --extra agentic
```

## Generar el índice de contextos

El modo de inferencia con retrieval necesita el índice local. El comando usa
por defecto `data/contexts.json`, el modelo
`sentence-transformers/multi-qa-MiniLM-L6-cos-v1` y guarda el índice en
`models/context_embeddings.pt`:

```bash
uv run python scripts/create_context_embeddings.py
```

La primera ejecución puede descargar el modelo de Hugging Face. Las rutas y el
modelo se pueden cambiar con `--contexts`, `--output` y `--model`.
El destino predeterminado `models/context_embeddings.pt` está versionado y el
comando lo sobrescribe; usa `--output` si quieres conservar esa copia:

```bash
uv run python scripts/create_context_embeddings.py --output models/context_embeddings_local.pt
```

## Ejecutar inferencia

Ejemplo con el modelo causal predeterminado del script:

```bash
uv run python scripts/experiments/infer_and_evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct
```

Con otro índice y otra carpeta de salida:

```powershell
uv run python scripts/experiments/infer_and_evaluate.py `
  --model Qwen/Qwen2.5-1.5B-Instruct `
  --context-index models/context_embeddings_local.pt `
  --output-dir results/experiments/readme_inference
```

Por defecto, el script usa `prompts/primer.md`, crea un split de test del 20 %
con semilla 42 y selecciona `retrieved`. Este modo requiere el índice anterior
y usa el fallback v3: si el resultado local no cumple sus criterios de
aceptación, el recuperador puede consultar la web. Los modos `original` y
`none`, seleccionables con `--context-mode`, no ejecutan ese retrieval.

El script guarda `predictions.json`, `metrics.json` y
`experiment_config.json` en `results/experiments/inference/` por defecto. Se
puede cambiar la carpeta con `--output-dir`. La inferencia carga el modelo
indicado y puede requerir recursos de hardware y descargas adicionales.

`main.py` es una consola para hacer preguntas a uno de los cuatro sistemas ya
evaluados (requiere CUDA); los flujos de experimentación se ejecutan mediante los
scripts descritos en la documentación.

## Entrenamiento

El fine-tuning supervisado tiene un punto de entrada configurable y una
configuración de modelos en `configs/finetuning_models.json`. Consulta
[finetuning.md](finetuning.md) para los comandos, opciones y artefactos
existentes. Los requisitos de hardware dependen del modelo y del método de
entrenamiento.
