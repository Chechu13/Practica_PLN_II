# Documentación

Este índice reúne guías para entender, ejecutar y evaluar el proyecto. El
[README principal](../README.md) ofrece el resumen del proyecto y sus resultados.

## Guías generales

- [Inicio rápido](getting_started.md): entorno, pruebas, generación del índice
  de contextos e inferencia.
- [Arquitectura y flujo de datos](architecture.md): entradas, preprocesamiento,
  retrieval, generación y evaluación.
- [Convenciones](conventions.md): idioma y formato de nombres, docstrings y
  comentarios.
- [Pruebas y calidad](testing_guide.md): comandos locales y alcance de la suite.

## Entrenamiento y experimentos

- [Resumen ampliado de experimentos y resultados](project_overview.md):
  descripción detallada conservada del README anterior.
- [Fine-tuning](finetuning.md): modelos registrados, opciones de contexto,
  comandos y artefactos del pipeline configurable.
- [Evaluación de retrieval y fallback](experiments/retrieval_quality_evaluation.md):
  protocolo, métricas y limitaciones.
- [Experimento de prompts de razonamiento](experiments/reasoning_prompt_experiment.md):
  diseño, ejecución y análisis.
- [Baseline single-agent](agents/single-agent.md): implementación y ejecución
  de los experimentos de agente único.
- [Multiagente](agents/multi-agent-ablation.md): arquitectura de cinco agentes,
  versión definitiva de dos y ejecución.
- [Registro de experimentos](../reports/experiments.md): configuración,
  resultados y limitaciones de las comparaciones de agentes.
