# Pruebas y calidad de código

El proyecto usa **pytest**. La suite unitaria está diseñada para ejecutarse en
CPU sin descargar checkpoints de Transformers, realizar búsquedas web reales ni
entrenar modelos. La carga de modelos, el acceso a buscadores y las operaciones
de sistema de archivos se simulan cuando corresponde; algunas pruebas pequeñas
ejercitan los modelos PyTorch con tensores.

## Instalar dependencias de desarrollo

```bash
uv sync --extra test --extra quality --extra agentic
```

Sin el extra `agentic`, los tests del multiagente se saltan. `uv run pytest -rs`
muestra los tests saltados y el motivo.

## Ejecutar pruebas

```bash
uv run pytest
```

Para ejecutar un módulo o subconjunto concreto:

```bash
uv run pytest tests/test_preprocess.py
uv run pytest tests/test_fallback_retriever.py -k threshold
```

Para generar un informe de cobertura:

```bash
uv run pytest --cov=src --cov-report=term-missing
```

## Análisis estático

Las herramientas de análisis estático son dependencias opcionales de desarrollo.
Ejecútalas desde la raíz del repositorio:

```bash
uv run flake8 src tests
uv run bandit -c pyproject.toml -r src
uv run vulture src --min-confidence 80
uv run mypy src
```

La configuración es deliberadamente conservadora. Revisa cada resultado en su
contexto en vez de suprimir avisos de forma global: algunos patrones dinámicos
de PyTorch y Transformers pueden ser difíciles de inferir para los analizadores.
Añade exclusiones específicas y documentadas solo después de confirmar que un
resultado es un falso positivo.

## Alcance

La suite cubre preprocesamiento y tokenización, métricas de QA, ranking de
retrieval semántico y puntuación léxica, decisiones de fallback local/web,
filtrado, ranking y errores de fragmentos web, dimensiones y límites
posicionales de tensores Transformer, y funciones puras de recompensa/semilla
de GRPO.

Los bucles de entrenamiento, la carga de checkpoints preentrenados, las
búsquedas reales y la generación de embeddings para todo el corpus son tareas de
integración o dependen del hardware. Se excluyen intencionadamente de la
ejecución unitaria predeterminada.

## Integración continua

GitHub Actions ejecuta este job en pushes a `master`, `main`, `feature/**` y
`parallel/**`, en pull requests dirigidos a `master` o `main`, y mediante
ejecución manual (`workflow_dispatch`). En cada caso ejecuta las pruebas y,
después, Flake8, Bandit, Vulture y Mypy.

El paso de pruebas es bloqueante. Los cuatro pasos de análisis estático usan
`continue-on-error: true`: sus resultados aparecen en los logs, pero un hallazgo
no hace fallar el job.
