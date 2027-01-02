# Registro de experimentos

Cada fila es una ejecución, salvo E-020, que es un recálculo. Los resultados anteriores al 2026-12-26 están en `results/` y resumidos en el `README.md`; todavía no se han pasado a este registro.

Las predicciones y las cachés web de E-001 a E-019 solo están en local, porque contienen fragmentos de páginas web de terceros.

## Resumen

| ID | Fecha | Sistema | Partición | EM | F1 | Llamadas por pregunta | Latencia media | Salidas |
|---|---|---|---|---|---|---|---|---|
| E-001 | 2026-12-26 | Agente único | test (70) | 80,00 | 84,57 | 0,84 | 2,56 s | `results/agents/test_single_agent_4bit/` |
| E-002 | 2026-12-26 | Cinco agentes | test (70) | 52,86 | 61,72 | 5,21 | 13,18 s | `results/agents/test_multi_agent_4bit/` |
| E-003 | 2026-12-26 | Agente único | train (100) | 62,00 | 70,38 | 0,85 | 1,64 s* | `results/agents/train100_single_agent_4bit/` |
| E-004 | 2026-12-26 | Cinco agentes | train (100) | 57,00 | 65,93 | 5,49 | 11,24 s* | `results/agents/train100_multi_agent_4bit/` |
| E-005 | 2026-12-26 | Cinco agentes, Synthesizer actual | train (otras 70) | 54,29 | 64,74 | 5,84 | 14,80 s* | `results/agents/train70b_multi_agent_4bit/` |
| E-006 | 2026-12-26 | Cinco agentes, Synthesizer con respuestas cortas | train (otras 70) | 62,86 | 70,11 | 5,76 | 12,70 s* | `results/agents/train70b_multi_agent_4bit_short/` |
| E-007 | 2026-12-26 | Agente único | train (las mismas 70 que E-005) | 64,29 | 72,34 | 0,90 | 1,05 s* | `results/agents/train70b_single_agent_4bit/` |
| E-008 | 2026-12-27 | Cinco agentes, Synthesizer con respuestas cortas | test (70) | 64,29 | 68,05 | 5,34 | 13,91 s | `results/agents/test_multi_agent_4bit_short/` |
| E-009 | 2026-12-27 | Agente único, 3.072 tokens de entrada | test (70) | 74,29 | 79,76 | 0,84 | 1,63 s | `results/agents/test_single_agent_4bit_3072/` |
| E-010 | 2026-12-27 | Cinco agentes, base de T-004 | train (140) | 60,71 | 64,64 | 5,52 | 17,19 s* | `results/agents/train140_multi_agent_4bit_base/` |
| E-011 | 2026-12-27 | Cinco agentes, 3 pasajes para el Extractor (A) | train (las mismas 140 que E-010) | 67,86 | 71,06 | 5,82 | 15,16 s* | `results/agents/train140_multi_agent_4bit_a/` |
| E-012 | 2026-12-27 | Multiagente sin Step Definer, Qwen2.5-7B | train (las mismas 140 que E-010) | 65,00 | 69,83 | 4,44 | 11,75 s* | `results/agents/train140_t006_multi_agent_4bit_qwen25_7b/` |
| E-013 | 2026-12-27 | Agente único, Qwen2.5-7B | train (las mismas 140) | 70,71 | 76,17 | 0,86 | 1,03 s* | `results/agents/train140_t006_single_agent_4bit_qwen25_7b/` |
| E-014 | 2026-12-27 | Multiagente sin Step Definer, Qwen3.5-9B | train (las mismas 140) | 63,57 | 67,13 | 4,48 | 25,79 s* | `results/agents/train140_t006_multi_agent_4bit_qwen35_9b/` |
| E-015 | 2026-12-27 | Agente único, Qwen3.5-9B | train (las mismas 140) | 70,71 | 76,95 | 0,86 | 1,06 s* | `results/agents/train140_t006_single_agent_4bit_qwen35_9b/` |
| E-016 | 2026-12-27 | Multiagente sin Step Definer, Gemma 4 12B | train (las mismas 140) | 63,57 | 74,43 | 3,49 | 22,62 s* | `results/agents/train140_t006_multi_agent_4bit_gemma4_12b/` |
| E-017 | 2026-12-27 | Agente único, Gemma 4 12B | train (las mismas 140) | 62,86 | 71,07 | 0,86 | 1,35 s* | `results/agents/train140_t006_single_agent_4bit_gemma4_12b/` |
| E-018 | 2026-12-30 | Tres agentes (Extractor, Synthesizer y Validator) | train (las mismas 140 que E-010) | 65,71 | 69,69 | 3,56 | 7,93 s* | `results/agents/train140_t005_multi_agent_4bit_3agents/` |
| E-019 | 2026-12-30 | Dos agentes (Extractor y Synthesizer), versión definitiva | test (70) | 72,86 | 79,26 | 2,00 | 4,98 s | `results/agents/test_multi_agent_4bit_2agents/` |
| E-020 | 2026-12-30 (recálculo) | Gemma 4 E4B, base / fine-tuned. **Recálculo** de respuestas guardadas, no es una ejecución nueva | otra partición (70) | 54,29† / 78,57 | 59,81† / 84,10 | no consta | no consta | `results/gemma4_comparison/gemma4_e4b/corrected/` |

\* Con caché web: no se puede comparar con la latencia de test.

† Provisional: 17 de las 70 respuestas se guardaron sin marca de fin.

## E-001 y E-002: agente único frente a cinco agentes

**Pregunta:** ¿mejora el sistema de cinco agentes al de un solo agente, y a qué coste?

### Configuración

| | E-001, agente único | E-002, cinco agentes |
|---|---|---|
| Script | `scripts/agents/run_single_agent.py` | `scripts/agents/run_multi_agent.py` |
| Prompt | `prompts/few_shot.md`, con 4 ejemplos de train | Uno por agente, sin ejemplos, en `src/agents/multi_agent/pipeline.py` |
| Límites propios | Ninguno | 3 subtareas, 2 consultas por subtarea y 1 reintento del Validator |

Común a los dos:
- **Modelo:** `Qwen/Qwen2.5-7B-Instruct`, revisión `a09a35458c702b33eeacc393d103063234e8bc28`, sin adaptador, en 4 bits (NF4, doble cuantización, cómputo en bfloat16).
- **Datos:** `data/questions_train.json`, partición 80/20 con semilla 42. Test: 54 preguntas respondibles y 16 no respondibles.
- **Recuperación:** `fallback_v3`, con búsqueda web en vivo, sin caché ni reintentos.
- **Generación:** sin muestreo, 2.048 tokens de entrada y 320 de salida como máximo por llamada.
- **Código:** commit `4fbf959`, sin cambios pendientes.
- **Versiones:** transformers 5.24.1, torch 2.11.0+cu128, bitsandbytes 0.50.2, langgraph 1.3.3 y ddgs 9.16.1.
- **Equipo:** RTX 5060 Ti de 16 GB. Se ejecutó primero E-001 y después E-002.

**Validez:** en las dos ejecuciones se completaron las 70 preguntas, sin errores. No se alcanzó el criterio de anulación, fijado antes de ejecutar: 10 búsquedas en vivo fallidas seguidas.

### Resultados

| Medida | E-001 | E-002 |
|---|---|---|
| EM / F1, total | 80,00 / 84,57 | 52,86 / 61,72 |
| EM / F1, respondibles | 74,07 / 80,00 | 42,59 / 54,08 |
| EM / F1, no respondibles | 100,00 / 100,00 | 87,50 / 87,50 |
| Cobertura (preguntas contestadas) | 49 de 70 | 41 de 70 |
| Abstenciones correctas | 16 de 16 | 14 de 16 |
| Abstenciones indebidas | 5 de 54 | 15 de 54 |
| Falsos aceptados | 0 de 16 | 2 de 16 |
| Llamadas al modelo, total | 59 | 365 |
| Tokens de entrada, total | 75.207 | 121.459 |
| Tokens de salida, total | 696 | 17.024 |
| Latencia media / p95 | 2,56 s / 8,00 s | 13,18 s / 35,91 s |
| Latencia media sin tiempo de red | 1,18 s | 9,52 s |
| Búsquedas web sin resultado o con error | 8 de 26 | 25 de 51 |
| Llamadas con la entrada cortada | 1 | 0 |
| Llamadas que agotan los 320 tokens de salida | 1 | 0 |
| Respuestas con JSON inválido | no aplica | 5 |
| Memoria máxima de GPU asignada | 6,65 GiB | 5,80 GiB |

E-001 hace menos de una llamada por pregunta porque se abstiene sin usar el modelo cuando no recupera ningún contexto.

**Diferencia E-002 menos E-001** (bootstrap pareado por pregunta: 10.000 remuestreos de las 70 diferencias con `random.Random(42).choices`, reiniciando la semilla en cada métrica, y percentiles 2,5 y 97,5; los decimales pueden variar con otra implementación):
- EM: -27,14 puntos, intervalo de confianza del 95 %: de -40,00 a -14,29.
- F1: -22,85 puntos, intervalo de confianza del 95 %: de -34,79 a -10,90.

### Análisis de errores
Revisión manual de las preguntas en las que el EM no coincide. Los dos aciertan 32 y los dos fallan 9.

**E-001 acierta y E-002 falla: 24 preguntas.**
- **12 abstenciones indebidas:**
  - En 7 no hubo borrador: q039, q094, q168, q208, q227, q294 y q309.
  - En 4 el borrador era correcto y el Validator lo rechazó: q042, q046, q124 y q173.
  - En 1 el borrador no era correcto y se rechazó: q249.
- **10 respuestas con el contenido correcto y otra redacción**, que el EM cuenta como fallo: q005, q022, q030, q075, q082, q093, q155, q157, q182 y q323.
- **2 falsos aceptados:** q181 y q282, dos entradas que no son preguntas completas.

**E-002 acierta y E-001 falla: 5 preguntas.**
- En 3, a E-001 le falló la búsqueda web: q045, q077 y q179.
- En 1, la entrada de E-001 superó los 2.048 tokens y se cortó: q177. El modelo siguió copiando el contexto hasta agotar los 320 tokens de salida, casi la mitad de los 696 de E-001.
- En 1, E-001 dio una respuesta más corta que la referencia: q109.

**Efecto de la web:** en las 40 preguntas en las que ninguno buscó en la web, el EM es 87,50 en E-001 y 57,50 en E-002. La diferencia se mantiene sin búsquedas web.

**Efecto de la redacción:** contando como aciertos las 10 respuestas correctas con otra redacción, E-002 llegaría a 47 de 70, frente a 56 de 70 en E-001. Es un recuento manual hecho después de ver los resultados, no una métrica del experimento.

### Limitaciones
- **Prompts distintos:** el agente único recibe 4 ejemplos resueltos, con respuestas cortas, y los cinco agentes ninguno. La diferencia no se puede atribuir solo a la arquitectura.
- **Web en vivo:** cada sistema pudo recibir resultados distintos para la misma pregunta. El buscador no permite distinguir un bloqueo de una búsqueda sin resultados.
- **Test ya usado:** configuraciones del agente único con `fallback_v3` y con `few-shot` ya se habían evaluado antes con estas 70 preguntas, lo que puede favorecerlo.
- **Una sola ejecución** por sistema y 70 preguntas. El intervalo recoge la variación entre preguntas, no entre ejecuciones.
- **Reintentos:** el sistema de cinco agentes repite llamadas cuando el Validator pide reintentar y no aparece evidencia nueva, lo que aumenta su coste.
- **Comparación con resultados anteriores:** no es directa, porque cambian la precisión del modelo y el límite de tokens de salida.

### Conclusión
Con este modelo y estas preguntas, cortas y factuales, el sistema de cinco agentes no mejora al agente único: obtiene peor EM y F1, se abstiene más veces sin motivo y necesita unas 6 veces más llamadas y unas 5 veces más tiempo por pregunta. Los pasos añadidos introducen nuevos puntos de fallo, como el rechazo de respuestas correctas por el Validator. Parte de la diferencia se debe a la redacción de las respuestas y a que los prompts no son equivalentes, así que el resultado vale para estas dos implementaciones y no para los sistemas multiagente en general.

Las predicciones de estas ejecuciones no están en el repositorio porque contienen fragmentos de páginas web de terceros.

## E-003 y E-004: diagnóstico en train de los fallos de cinco agentes

**Pregunta:** ¿qué agente pierde las respuestas y por qué?

### Configuración
Igual que E-001 y E-002, salvo:
- **Datos:** 100 preguntas de train, 80 respondibles y 20 no respondibles, las primeras de cada tipo en la partición barajada con semilla 42. Se excluyen los 4 ejemplos del prompt `few-shot` en los dos sistemas.
- **Web:** con caché, `results/agents/web_cache/train.json`. Se ejecutó primero E-003 y después E-004.
- **Código:** commit `4fbf959` con cambios sin confirmar: la exclusión de los ejemplos al elegir la muestra. Ese cambio está en `abd0952`, pero no se guardó copia del código ejecutado, así que no se puede comprobar que sea idéntico.

**Validez:** mismas 100 preguntas en las dos ejecuciones, sin errores.

### Resultados

| Medida | E-003 | E-004 |
|---|---|---|
| EM / F1, total | 62,00 / 70,38 | 57,00 / 65,93 |
| EM / F1, respondibles | 56,25 / 66,73 | 47,50 / 58,67 |
| EM / F1, no respondibles | 85,00 / 85,00 | 95,00 / 95,00 |
| Cobertura | 75 de 100 | 64 de 100 |
| Abstenciones indebidas | 8 de 80 | 17 de 80 |
| Falsos aceptados | 3 de 20 | 1 de 20 |
| Llamadas al modelo, total | 85 | 549 |
| Tokens de entrada / salida, total | 107.395 / 587 | 192.453 / 25.943 |
| Búsquedas en vivo sin resultado o con error | 9 de 34 | 20 de 42 |

En q345, q328 y q196, E-003 responde `""` seguido de una explicación, y la métrica lo cuenta como respuesta, no como abstención. El EM no cambia.

**Diferencia E-004 menos E-003** (mismo bootstrap que en E-001 y E-002): EM -5,00 puntos, IC 95 % de -14 a 4; F1 -4,45, IC 95 % de -12,57 a 3,75. No es concluyente. Aciertan los dos 49 preguntas, solo E-003 13, solo E-004 8 y ninguno 30.

### Causas de los 43 fallos de E-004
Clasificación manual por el primer componente que provoca el fallo, en `error_analysis.csv`.

| Causa | Fallos | E-003 acierta | Dudosos |
|---|---|---|---|
| Synthesizer: contenido correcto, otra redacción | 16 | 6 | 0 |
| Retriever: ningún pasaje con la respuesta | 12 | 1 | 3 |
| Validator: rechaza un borrador correcto | 6 | 4 | 3 |
| Synthesizer: contenido incorrecto o incompleto con la evidencia | 5 | 1 | 2 |
| Búsqueda web fallida | 2 | 0 | 1 |
| Synthesizer: se abstiene con la evidencia | 1 | 1 | 1 |
| Entrada sin sentido aceptada | 1 | 0 | 0 |
| **Total** | **43** | **13** | **10** |

### Limitaciones
- **Caché:** solo guarda búsquedas con éxito, así que E-004 repitió en vivo las que fallaron en E-003. De ahí salen 4 de sus 8 aciertos exclusivos: q007, q060, q116 y q289. En q158 le perjudicó.
- **Clasificación:** la hizo una sola persona o agente, y 10 casos son dudosos.
- **Prompts distintos** y una sola ejecución por sistema, como en E-001 y E-002.

### Conclusión
En esta muestra, la mayoría de los fallos de los cinco agentes (30 de 43) también los tiene el agente único. En los otros 13 pesan sobre todo la redacción del Synthesizer (6) y los rechazos del Validator (4). La ventaja del agente único es menor que en test y no concluyente; no se ha comprobado por qué.

## E-005 y E-006: respuestas cortas en el Synthesizer

**Pregunta:** ¿mejora el sistema de cinco agentes si el Synthesizer pide la respuesta más corta y completa y recibe los mismos 4 ejemplos que el agente único?

### Configuración
Igual que E-004, salvo:
- **Prompt:** E-005 usa el Synthesizer actual y E-006 el de `prompts/synthesizer_short_few_shot.md` (`--short-synthesizer`). Es lo único que cambia entre las dos.
- **Datos:** 70 preguntas de train, 56 respondibles y 14 no respondibles, distintas de las 100 de E-003 y E-004, de los 4 ejemplos y de test.
- **Entrada:** 3.072 tokens como máximo, para que los ejemplos no corten la evidencia.
- **Web:** caché nueva, `results/agents/web_cache/train_b.json`, que guarda también las búsquedas fallidas para que las dos reciban lo mismo.
- **Código:** commit `4fbf959` con cambios sin confirmar, que después se guardaron en `abd0952`. Ese commit añade además dos opciones a `run_single_agent.py` y su test, que no existían al ejecutar; `run_multi_agent.py` y el resto son iguales.

**Criterio, fijado antes de ejecutar:** hay mejora clara solo si el IC 95 % de la diferencia de EM queda por encima de 0.

**Validez:** mismas 70 preguntas, sin errores ni entradas cortadas.

### Resultados

| Medida | E-005, antes | E-006, después |
|---|---|---|
| EM / F1, total | 54,29 / 64,74 | 62,86 / 70,11 |
| EM / F1, respondibles | 44,64 / 57,71 | 53,57 / 62,64 |
| EM / F1, no respondibles | 92,86 / 92,86 | 100,00 / 100,00 |
| Cobertura | 42 de 70 | 42 de 70 |
| Abstenciones indebidas | 15 de 56 | 14 de 56 |
| Falsos aceptados | 1 de 14 | 0 de 14 |
| Llamadas al modelo, total | 409 | 403 |
| Tokens de entrada / salida, total | 151.975 / 20.310 | 221.365 / 19.429 |

**Diferencia E-006 menos E-005** (mismo bootstrap que en E-001 y E-002):
- EM: +8,57 puntos, IC 95 % de 1,43 a 17,14. Se cumple el criterio.
- F1: +5,38 puntos, IC 95 % de 0,37 a 11,11.

### Preguntas que cambian
- **De fallo a acierto, 7:** 6 por redacción (q198, q290, q107, q211, q256 y q085) y 1 por abstenerse ante una entrada sin sentido (q134).
- **De acierto a fallo, 1:** q325, que pierde la palabra «version».
- **Empeoran sin que el EM lo refleje, 3:** q245 y q002 pasan de abstenerse a dar una respuesta distinta de la referencia, y en q035 el Validator rechaza la respuesta corta.

Los fallos por redacción bajan de 15 a 9. La clasificación manual, con 5 casos dudosos, está en `changes_analysis.csv`.

### Limitaciones
- **Evidencia limitada:** solo cambian 8 preguntas. En las respondibles el IC 95 % de EM va de 0,00 a 17,86, y la prueba exacta de McNemar, añadida después, da p = 0,07.
- **Dos cambios a la vez:** no se puede separar el efecto de la instrucción del de los ejemplos.
- **Partición:** son preguntas de train, con una sola ejecución por versión. No se pueden comparar con E-001 a E-004, porque las preguntas son otras.

### Conclusión
El cambio mejora el EM según el criterio fijado, con evidencia limitada y un 46 % más de tokens de entrada. Corrige sobre todo la forma de las respuestas. No muestra que el sistema de cinco agentes supere al agente único: esa comparación está en E-007.

## E-007: agente único con las mismas 70 preguntas

**Pregunta:** ¿hay diferencia entre el agente único y los cinco agentes con respuestas cortas (E-006) cuando los dos llevan los mismos 4 ejemplos?

### Configuración
Igual que E-003, salvo las 70 preguntas, el límite de 3.072 tokens de entrada y la caché web, que son los de E-006. El código es el de `abd0952`, aunque la configuración guardada indica `4fbf959` con cambios porque se ejecutó antes del commit.

**Criterio, fijado antes de ejecutar:** hay diferencia clara solo si el IC 95 % de la diferencia de EM no contiene el 0.

**Validez:** mismas 70 preguntas, sin errores ni entradas cortadas. Las 31 búsquedas web salieron de la caché.

### Resultados

| Medida | E-007, agente único | E-006, cinco agentes |
|---|---|---|
| EM / F1, total | 64,29 / 72,34 | 62,86 / 70,11 |
| EM / F1, respondibles | 60,71 / 70,79 | 53,57 / 62,64 |
| EM / F1, no respondibles | 78,57 / 78,57 | 100,00 / 100,00 |
| Cobertura | 51 de 70 | 42 de 70 |
| Abstenciones indebidas | 8 de 56 | 14 de 56 |
| Falsos aceptados | 3 de 14 | 0 de 14 |
| Llamadas al modelo, total | 63 | 403 |
| Tokens de entrada / salida, total | 80.126 / 367 | 221.365 / 19.429 |

Uno de los falsos aceptados de E-007, q218, es una abstención escrita como frase, que la métrica no reconoce.

**Diferencia E-006 menos E-007** (mismo bootstrap que en E-001 y E-002):
- EM: -1,43 puntos, IC 95 % de -10,00 a 7,14. No hay diferencia clara.
- F1: -2,23 puntos, IC 95 % de -10,95 a 6,19.
- EM de la versión anterior, E-005 menos E-007: -10,00 puntos, IC 95 % de -20,00 a 0,00.

### Quién acierta
Los dos 40, solo E-007 5, solo E-006 4 y ninguno 21. El detalle está en `comparison_analysis.csv`, con 4 casos dudosos.
- **Solo el agente único:** 2 por redacción (q117 y q325) y 3 por rechazo del Validator (q074, q029 y q246). De esas 3, solo q074 habría sido acierto de EM si el Validator la hubiera aceptado.
- **Solo los cinco agentes:** 3 por abstenerse mejor (q317, q134 y q218) y 1 por reformular la consulta (q224).

### Limitaciones
- **No demuestra que sean equivalentes:** con 70 preguntas el intervalo es ancho.
- **E-006 puede salir favorecido:** esa versión se eligió por su resultado con estas mismas preguntas.
- **Partición:** son preguntas de train, con una sola ejecución por sistema. La versión nueva se midió después en test, en E-008.

### Conclusión
Con los mismos ejemplos no se observa una diferencia clara de EM entre los dos sistemas. El agente único acierta más preguntas respondibles y los cinco agentes se abstienen mejor, pero ninguna de las dos diferencias es clara por separado. Los cinco agentes hacen 6,4 veces más llamadas y usan 2,8 veces más tokens de entrada sin mejorar el resultado total.

## E-008 y E-009: los dos sistemas en test con los mismos ejemplos

**Pregunta:** ¿hay diferencia en test entre los cinco agentes con respuestas cortas y el agente único cuando los dos llevan los mismos 4 ejemplos?

### Configuración
Igual que E-001 y E-002, salvo:
- **Prompt de los cinco agentes:** Synthesizer con respuestas cortas (`--short-synthesizer`), la versión elegida en train con E-005 y E-006.
- **Entrada:** 3.072 tokens como máximo en los dos.
- **Código:** commit `364c6eb`, sin cambios pendientes.
- **Orden:** primero E-008 y después E-009, con búsqueda web en vivo, sin caché ni reintentos.

**Lectura:** la misma que en E-007, hay diferencia clara solo si el IC 95 % de la diferencia de EM no contiene el 0. No consta un criterio anotado para estas dos ejecuciones antes de lanzarlas.

**Validez:** las 70 preguntas completas en las dos, sin errores ni entradas cortadas. Como máximo hubo 5 búsquedas en vivo fallidas seguidas en E-008 y 4 en E-009; el límite de anulación es 10.

**Pasada no usada:** `results/agents/test_multi_agent_4bit_v2/` quedó interrumpida en 29 de 70 preguntas y se lanzó sin `--short-synthesizer`, con 2.048 tokens. No tiene métricas y no se usa en ningún resultado.

### Resultados

| Medida | E-008, cinco agentes | E-009, agente único |
|---|---|---|
| EM / F1, total | 64,29 / 68,05 | 74,29 / 79,76 |
| EM / F1, respondibles | 57,41 / 62,29 | 68,52 / 75,62 |
| EM / F1, no respondibles | 87,50 / 87,50 | 93,75 / 93,75 |
| Cobertura | 42 de 70 | 47 de 70 |
| Abstenciones indebidas | 14 de 54 | 8 de 54 |
| Falsos aceptados | 2 de 16 | 1 de 16 |
| Llamadas al modelo, total | 374 | 59 |
| Tokens de entrada / salida, total | 181.648 / 17.176 | 76.719 / 395 |
| Latencia media / p95 | 13,91 s / 38,65 s | 1,63 s / 3,24 s |
| Latencia media sin tiempo de red | 10,15 s | 0,98 s |
| Búsquedas web sin resultado o con error | 23 de 53 | 10 de 26 |
| Memoria máxima de GPU asignada | 6,42 GiB | 6,95 GiB |

**Diferencia E-008 menos E-009** (mismo bootstrap que en E-001 y E-002):
- EM: -10,00 puntos, IC 95 % de -22,86 a 2,86. No hay diferencia clara.
- F1: -11,71 puntos, IC 95 % de -24,51 a 1,24.

Aciertan los dos 37 preguntas, solo E-008 8, solo E-009 15 y ninguno 10. La prueba exacta de McNemar, añadida después, da p = 0,21.

No se han analizado los fallos pregunta a pregunta, para no sacar mejoras del test.

### Limitaciones
- **Test ya usado:** estas 70 preguntas se evaluaron antes en E-001, E-002 y en configuraciones anteriores del agente único. Los fallos de E-001 y E-002 se revisaron a mano, así que ya no es una muestra nueva.
- **Web en vivo:** cada sistema pudo recibir resultados distintos para la misma pregunta.
- **Una sola ejecución** por sistema. El agente único pasa de 80,00 de EM en E-001 a 74,29 en E-009, con otro límite de entrada, otro commit y otras búsquedas en vivo. El intervalo no recoge esa variación entre ejecuciones.
- **No demuestra que sean equivalentes:** con 70 preguntas el intervalo es ancho.

### Conclusión
La estimación favorece al agente único en EM y F1, pero ninguno de los dos intervalos excluye el 0. Los cinco agentes hacen 6,3 veces más llamadas, usan 2,4 veces más tokens de entrada y tardan 8,5 veces más por pregunta, sin que se observe una mejora.

## E-010 y E-011: más pasajes para el Extractor (A), y opciones B y C

**Pregunta:** ¿mejora el sistema de cinco agentes con alguno de estos tres cambios del flujo?
- **A** (`--extractor-passages 3`): el Extractor recibe hasta 3 pasajes por consulta en vez de 1.
- **B** (`--accept-repeated-draft`): se acepta el borrador que el Synthesizer repite después de un rechazo del Validator.
- **C** (`--skip-step-definer`): no se llama al modelo en el Step Definer si el plan tiene un solo paso.

### Configuración
Igual que E-006, salvo:
- **Datos:** 140 preguntas de train (`configs/train_question_ids_t004.txt`): 106 respondibles sin usar y 34 no respondibles reutilizadas de E-003 a E-007. Los dos grupos se informan por separado.
- **Entrada:** 4.096 tokens como máximo. La entrada más larga tuvo 2.758.
- **Web:** caché nueva, `results/agents/web_cache/train_t004.json`, que guarda también las búsquedas fallidas. Se ejecutó primero E-010 y después E-011.
- **Código:** commit `015ad24`, sin cambios pendientes.
- **Diferencia entre las dos:** E-010 no lleva opciones y E-011 lleva solo A.

**B y C no se han ejecutado con el modelo.** Solo quitan llamadas, así que se calculan pasando por el pipeline las respuestas guardadas de E-010 y E-011. Sin opciones se reproducen exactamente las 140 respuestas y trazas de cada pasada. Para repetirlo hacen falta las predicciones locales:

```
python scripts/agents/replay_flow_options.py --base results/agents/train140_multi_agent_4bit_base --variant results/agents/train140_multi_agent_4bit_a
```

**Criterio, fijado antes de ejecutar:**
- **A, comparación principal:** se queda si el IC 95 % de la mejora de EM en las 106 respondibles queda por encima de 0 y añade como mucho 1 falso aceptado en las 34 no respondibles. Si no es concluyente, no se activa.
- **B:** se queda si gana aciertos y cumple el mismo límite de falsos aceptados.
- **C:** se queda.
- B, C y las combinaciones son secundarias.

**Validez:** mismas 140 preguntas, sin errores ni entradas cortadas.

### Resultados de A

| Medida | E-010, base | E-011, A |
|---|---|---|
| EM / F1, 106 respondibles | 50,94 / 56,13 | 59,43 / 63,66 |
| EM / F1, 34 no respondibles | 91,18 / 91,18 | 94,12 / 94,12 |
| Cobertura | 72 de 140 | 77 de 140 |
| Abstenciones indebidas | 37 de 106 | 31 de 106 |
| Falsos aceptados | 3 de 34 | 2 de 34 |
| Llamadas al modelo, total | 773 | 815 |
| Tokens de entrada / salida, total | 383.951 / 37.921 | 516.293 / 40.753 |
| Búsquedas web: en vivo / de la caché | 120 / 1 | 52 / 77 |
| Búsquedas en vivo sin resultado o con error | 55 de 120 | 24 de 52 |

**Diferencia E-011 menos E-010 en las 106 respondibles** (mismo bootstrap que en E-001 y E-002):
- EM: +8,49 puntos (de 54 a 63 aciertos), IC 95 % de 0,00 a 16,98. El límite inferior es exactamente 0, no un redondeo. **No se cumple el criterio.**
- F1: +7,53 puntos, IC 95 % de -0,49 a 15,65.

Ganan 15 preguntas y pierden 6. La prueba exacta de McNemar, añadida después, da p = 0,078.

### Resultados de B y C

| Configuración | EM / F1, 106 respondibles | EM y F1, 34 no respondibles | Abstenciones indebidas | Falsos aceptados | Llamadas | Tokens de entrada / salida |
|---|---|---|---|---|---|---|
| Base (E-010) | 50,94 / 56,13 | 91,18 | 37 | 3 | 773 | 383.951 / 37.921 |
| Base + B | 58,49 / 65,29 | 85,29 | 24 | 5 | 758 | 375.383 / 36.664 |
| Base + C | 50,94 / 56,13 | 91,18 | 37 | 3 | 637 | 360.747 / 35.223 |
| Base + B + C | 58,49 / 65,29 | 85,29 | 24 | 5 | 622 | 352.179 / 33.966 |
| A (E-011) | 59,43 / 63,66 | 94,12 | 31 | 2 | 815 | 516.293 / 40.753 |
| A + B | 66,04 / 71,61 | 85,29 | 17 | 5 | 798 | 505.231 / 39.287 |
| A + C | 59,43 / 63,66 | 94,12 | 31 | 2 | 679 | 493.089 / 38.055 |
| A + B + C | 66,04 / 71,61 | 85,29 | 17 | 5 | 662 | 482.027 / 36.589 |

Diferencias pareadas. Con C, sola o combinada, son las mismas, porque C no cambia ninguna respuesta:

| Comparación | EM, respondibles (IC 95 %) | F1, respondibles (IC 95 %) | EM, no respondibles (IC 95 %) | Falsos aceptados |
|---|---|---|---|---|
| Base + B menos base | +7,55 (2,83 a 13,21) | +9,16 (4,32 a 14,74) | -5,88 (-14,71 a 0,00) | +2 |
| A + B menos A | +6,60 (1,89 a 11,32) | +7,95 (3,25 a 13,23) | -8,82 (-20,59 a 0,00) | +3 |
| A + B menos base | +15,09 (6,60 a 24,53) | +15,48 (6,77 a 24,51) | -5,88 (-14,71 a 0,00) | +2 |

- **B no cumple el criterio.** Gana aciertos, 8 sobre la base y 7 sobre A, pero añade 2 falsos aceptados respecto a la base (q136 y q317), y el límite era 1. En las respondibles no puede perder aciertos, porque solo cambia abstenciones por respuestas: ese intervalo no mide su daño.
  - Sobre la base acepta 15 borradores: 8 aciertos (q300, q036, q311, q135, q166, q293, q188 y q071), 5 respuestas que el EM cuenta como fallo (q269, q259, q306, q054 y q050) y los 2 falsos aceptados.
  - Sobre A acepta 17: 7 aciertos (q300, q200, q311, q135, q166, q293 y q188), 7 fallos (q061, q269, q190, q259, q105, q054 y q050) y 3 falsos aceptados (q136, q317 y q218).
- **C se queda, según el criterio.** Da las mismas 140 respuestas con 136 llamadas menos en cada pasada: un 18 % menos sobre la base y un 17 % sobre A. Los tokens de entrada bajan un 6 % y un 4 %.

### De dónde sale el cambio de A
Clasificación de las 21 respondibles que cambian de EM, según las trazas y lo que apoya la respuesta. La hizo una sola persona o agente, después de ver los resultados.

| Origen | Ganan | Pierden |
|---|---|---|
| Un pasaje alternativo con la respuesta | 8 | 0 |
| Una búsqueda web distinta | 4 | 4 |
| Otra cosa: con el mismo pasaje, un agente decide distinto | 3 | 2 |
| **Total** | **15** | **6** |

- **Pasaje alternativo:** en q213, q156, q264, q214 y q121, la base nunca recuperó la respuesta. En q201, q318 y q320 ya la tenía, y el alternativo la refuerza; en q201 solo cambia la redacción («Wilhelm Röntgen»).
- **Búsqueda web distinta:** ganan q004, q260, q189 y q276, y pierden q342, q171, q040 y q021. En q021 cambia «four» por «4», que es correcto pero falla en EM.
- **Otra cosa:**
  - Ganan q138, q036 y q071. En q036 el pasaje llega como alternativo, pero la base también lo tenía y el Validator lo rechazó.
  - Pierden q200, por rechazo del Validator, y q062, porque el Extractor descarta entre 3 pasajes el que antes aceptaba.

**Cuánto puede deberse a la web:**
- **Las consultas repetidas no influyen.** Las 73 consultas web comunes a las dos pasadas salieron de la caché en E-011, también las fallidas, y dieron lo mismo. Cada una de las 172 consultas distintas se buscó en vivo una sola vez.
- **Las consultas nuevas sí pueden influir.** Con más pasajes, el Extractor propone otras consultas, y las 52 búsquedas en vivo de E-011 son de este tipo. Su resultado depende también de si el buscador respondía en ese momento: falló el 46 % en las dos pasadas.
- **En total, 8 de los 21 cambios** se apoyan en una búsqueda distinta: 4 a favor y 4 en contra. El saldo es 0, así que no se ve que la web explique la mejora neta de 9 aciertos. No se puede saber qué habría pasado con otras respuestas del buscador.

### Limitaciones
- **No respondibles reutilizadas:** las 34 ya se usaron en el diagnóstico que dio lugar a estos cambios. Con 34, uno o dos falsos aceptados deciden el veredicto de B.
- **Una sola ejecución** por pasada, en train. El intervalo recoge la variación entre preguntas, no entre ejecuciones ni del buscador.
- **Varias comparaciones:** las de B, C y las combinaciones son secundarias y no se corrigen por su número.
- **Caché compartida:** la segunda pasada reutiliza búsquedas de la primera, así que las latencias no se pueden comparar.
- **Averías guardadas en la caché:** las 79 búsquedas fallidas de `train_t004.json`, de 172, son errores técnicos: 76 `TimeoutException` y 3 errores de conexión. Ninguna es una búsqueda que respondiera sin resultados. En esas consultas el sistema se quedó sin evidencia web por un fallo del buscador, y E-011 reprodujo 35 de esos fallos desde la caché.

### Conclusión
A no cumple el criterio: la estimación es positiva y añade aciertos sin aumentar los falsos aceptados, pero el intervalo de EM incluye el 0. El resultado no es concluyente, que no es lo mismo que demostrar que A no sirve. Además gasta un 34 % más de tokens de entrada. B recupera aciertos a cambio de más falsos aceptados de los permitidos, y tampoco cumple. C sí se queda: ahorra llamadas sin cambiar ninguna respuesta. Con el criterio fijado, el único cambio que se activa es C.

## E-012 a E-017: tres modelos base en los dos sistemas
Pregunta: ¿mejora el multiagente con un modelo base más potente? El criterio se fijó antes de medir: un modelo nuevo se adopta si el intervalo del 97,5 % de la mejora de EM en las 106 respondibles queda por encima de 0 y añade como mucho 1 falso aceptado en las 34 no respondibles.

### Configuración
- **Modelos:** `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3.5-9B` y `google/gemma-4-12B-it`, sin adaptador, en 4 bits, sin muestreo y con el modo de razonamiento desactivado.
- **Commit:** `14c71ec`, sin cambios pendientes, en las seis pasadas. La revisión de cada modelo está en su `experiment_config.json`.
- **Datos:** las 140 preguntas de train de E-010 (`configs/train_question_ids_t004.txt`): 106 respondibles y 34 no respondibles.
- **Límites:** 4.096 tokens de entrada y 320 de salida. Retriever `fallback_v3`.
- **Multiagente:** `--short-synthesizer` y `--skip-step-definer`. **Agente único:** `few-shot` con 4 ejemplos.
- **Web:** caché común, vacía al empezar (`results/agents/web_cache/train_t006.json`), que guarda también las búsquedas fallidas. Orden: E-012 a E-017.
- **Diferencia entre modelos:** cada uno usa su configuración de fábrica. Qwen2.5 lleva una penalización por repetición de 1,05 y los otros dos no.
- **Cálculo:** `scripts/agents/compare_base_models.py`, con bootstrap pareado de 10.000 remuestreos y semilla 42.

### Resultados
Las seis pasadas son válidas: 140 preguntas, 0 errores y 0 entradas recortadas.

| Pasada | EM / F1, respondibles | Abstenciones indebidas (de 106) | Falsos aceptados (de 34) | Llamadas | Tokens de entrada / salida |
|---|---|---|---|---|---|
| E-012, multiagente, Qwen2.5-7B | 55,66 / 62,04 | 30 | 2 | 622 | 359.022 / 33.614 |
| E-014, multiagente, Qwen3.5-9B | 51,89 / 56,58 | 41 | 0 | 627 | 367.173 / 51.279 |
| E-016, multiagente, Gemma 4 12B | 51,89 / 66,23 | 25 | 0 | 488 | 248.031 / 34.248 |
| E-013, agente único, Qwen2.5-7B | 65,09 / 72,30 | 16 | 4 | 120 | 152.945 / 740 |
| E-015, agente único, Qwen3.5-9B | 63,21 / 71,44 | 16 | 2 | 120 | 158.022 / 587 |
| E-017, agente único, Gemma 4 12B | 50,94 / 61,79 | 29 | 0 | 120 | 156.042 / 547 |

**Principal: multiagente con cada modelo nuevo menos multiagente con Qwen2.5-7B**

| Modelo | EM, respondibles (IC 97,5 %) | Gana / pierde | Falsos aceptados | Criterio |
|---|---|---|---|---|
| Qwen3.5-9B | -3,77 (-16,04 a 7,55) | 14 / 18 | -2 | no cumple |
| Gemma 4 12B | -3,77 (-15,09 a 7,55) | 13 / 17 | -2 | no cumple |

Sin las preguntas con fallos web, la diferencia es -3,90 (-16,88 a 7,79) con Qwen3.5-9B, en 77 respondibles, y -6,10 (-18,29 a 6,10) con Gemma 4 12B, en 82.

**Secundaria: multiagente menos agente único, con el mismo modelo**

| Modelo | EM, respondibles (IC 95 %) | Gana / pierde | Falsos aceptados |
|---|---|---|---|
| Qwen2.5-7B | -9,43 (-17,92 a -0,94) | 7 / 17 | -2 |
| Qwen3.5-9B | -11,32 (-20,75 a -1,89) | 7 / 19 | -2 |
| Gemma 4 12B | +0,94 (-5,66 a 8,49) | 8 / 7 | 0 |

Sin las preguntas con fallos web, la de Qwen2.5-7B pasa a -8,33 (-17,86 a 0,00), en 84 respondibles.

### Análisis de errores
Hecho después de ver los resultados.

| Multiagente | Fallos de EM | Abstención | Respuesta parcial (F1 > 0) | De ellas, contienen la referencia entera | Errónea (F1 = 0) |
|---|---|---|---|---|---|
| Qwen2.5-7B | 47 | 30 | 12 | 4 | 5 |
| Qwen3.5-9B | 51 | 41 | 10 | 6 | 0 |
| Gemma 4 12B | 51 | 25 | 23 | 18 | 3 |

Agente que provoca la abstención indebida:

| Multiagente | Extractor | Synthesizer | Validator | Borradores correctos que rechaza el Validator |
|---|---|---|---|---|
| Qwen2.5-7B | 12 | 4 | 14 | 9 |
| Qwen3.5-9B | 16 | 0 | 25 | 17 |
| Gemma 4 12B | 23 | 2 | 0 | 0 |

- **Qwen3.5-9B** pierde sobre todo por su Validator, que rechaza 17 respuestas correctas.
- **Gemma 4 12B** pierde sobre todo por añadir palabras: «48 teams» por «48» o «Pope Benedict XVI» por «Benedict XVI». Su F1 es 4,19 puntos mayor que el de Qwen2.5-7B, pero el intervalo del 97,5 % va de -5,38 a 13,99 y no es concluyente.
- **Primer borrador, sin Validator** (cálculo exploratorio con las trazas): acertaría 68, 71 y 55 de 106 y aceptaría 3, 1 y 0 falsas de 34, con Qwen2.5-7B, Qwen3.5-9B y Gemma 4 12B. Es una hipótesis para otra prueba, no un resultado.
- **Fallos de formato:** en q052, Qwen3.5-9B se abstuvo por un JSON con una coma de más. Aunque contara como acierto, quedaría en 56 de 106 y no cumpliría. Los otros dos JSON inválidos, q334 y q210, son de no respondibles y acaban en abstención correcta.

### Limitaciones
- **Poca potencia:** con 106 respondibles solo se detectan bien mejoras de unos 13 a 16 puntos.
- **Preguntas reutilizadas:** las 140 ya se usaron en E-010 y E-011.
- **Evidencia distinta:** cada modelo redacta sus consultas web. Fallaron búsquedas en 34, 32 y 26 preguntas de E-012, E-014 y E-016. Los tres agentes únicos sí recibieron la misma evidencia.
- **Prompts:** se escribieron y ajustaron con Qwen2.5-7B, lo que puede perjudicar a los otros dos modelos.
- **Variación entre ejecuciones:** E-012 da 55,66 de EM en respondibles, y la base de T-004 con C daba 50,94 en las mismas preguntas. La causa probable es la web, porque la caché es distinta; no se ha comprobado pregunta a pregunta.
- **Latencia:** con caché compartida, no se puede comparar entre pasadas.
- **Varias comparaciones:** las secundarias no se corrigen por su número.

### Conclusión
Ningún modelo nuevo cumple el criterio, así que el multiagente sigue con Qwen2.5-7B. No se ha demostrado que los otros dos sean peores: los intervalos incluyen el 0. Con los dos Qwen, el multiagente acierta menos que el agente único; con Gemma 4 12B no hay diferencia clara.

## E-018 y E-019: multiagente con menos agentes
Pregunta: ¿funciona igual o mejor el multiagente con menos agentes?

**Criterio, fijado antes de medir en train.** Una versión con tres agentes (Extractor, Synthesizer y Validator) o con dos (sin Validator) sustituye a la de cinco si acierta al menos 91 de las 140 preguntas, como E-012, y tiene como máximo 3 falsos aceptados de 34. Si cumplen las dos, la de más aciertos; si empatan, la más pequeña. Después, la elegida se mide una vez en test y se publica lo que salga.

### Configuración
- **Modelo:** `Qwen/Qwen2.5-7B-Instruct`, sin adaptador, en 4 bits y sin muestreo. Retriever `fallback_v3` y `--short-synthesizer`.
- **Código:** commit `6681ae6`, sin cambios pendientes, en las dos.
- **Límites:** 4.096 tokens de entrada y 320 de salida.
- **E-018, train:** `--skip-planner`, que quita el Planner y el Step Definer. Las 140 preguntas de E-012, con una copia de su caché web.
- **E-019, test:** `--skip-planner --skip-validator`, con la web en vivo, sin caché ni reintentos.
- **Dos agentes en train:** no se ejecutó. Se calcula con las respuestas de E-018: el primer borrador del Synthesizer es la respuesta final. En una prueba de 5 preguntas, la ejecución real y el cálculo coincidieron.
- **Referencia:** E-012 ya se saltaba el Step Definer cuando el plan tenía un solo paso.
- **Cálculo:** `scripts/agents/compare_flow_variants.py`, con bootstrap pareado de 10.000 remuestreos y semilla 42.

Las dos pasadas son válidas: 0 errores y 0 entradas recortadas.

### Resultados en train
| Versión | Aciertos (de 140) | EM / F1, total | EM / F1, respondibles | Falsos aceptados (de 34) | Llamadas | Tokens de entrada / salida | Criterio |
|---|---|---|---|---|---|---|---|
| E-012, cinco agentes | 91 | 65,00 / 69,83 | 55,66 / 62,04 | 2 | 622 | 359.022 / 33.614 | referencia |
| E-018, tres agentes | 92 | 65,71 / 69,69 | 55,66 / 60,91 | 1 | 498 | 354.319 / 23.943 | cumple |
| Dos agentes, calculado | 99 | 70,71 / 76,52 | 63,21 / 70,87 | 2 | 289 | 231.971 / 13.140 | cumple, elegida |
| E-013, agente único | 99 | 70,71 / 76,17 | 65,09 / 72,30 | 4 | 120 | 152.945 / 740 | no compite |

| Diferencia, 140 preguntas | EM (IC 95 %) | F1 (IC 95 %) | Gana / pierde |
|---|---|---|---|
| Tres agentes menos cinco | +0,71 (-3,57 a 5,00) | -0,14 (-4,43 a 4,29) | 5 / 4 |
| Dos agentes menos cinco | +5,71 (0,71 a 11,43) | +6,68 (1,19 a 12,35) | 12 / 4 |
| Dos agentes menos agente único | 0,00 (-5,00 a 5,00) | +0,35 (-4,39 a 4,94) | 7 / 7 |

### Resultados en test
| Medida | E-019, dos agentes | E-009, agente único | E-008, cinco agentes |
|---|---|---|---|
| EM / F1, total | 72,86 / 79,26 | 74,29 / 79,76 | 64,29 / 68,05 |
| EM / F1, respondibles | 68,52 / 76,82 | 68,52 / 75,62 | 57,41 / 62,29 |
| EM / F1, no respondibles | 87,50 / 87,50 | 93,75 / 93,75 | 87,50 / 87,50 |
| Abstenciones indebidas | 3 de 54 | 8 de 54 | 14 de 54 |
| Falsos aceptados | 2 de 16 | 1 de 16 | 2 de 16 |
| Llamadas al modelo, total | 140 | 59 | 374 |
| Tokens de entrada / salida, total | 121.256 / 5.964 | 76.719 / 395 | 181.648 / 17.176 |
| Latencia media / p95 | 4,98 s / 11,13 s | 1,63 s / 3,24 s | 13,91 s / 38,65 s |
| Latencia media sin tiempo de red | 4,09 s | 0,98 s | 10,15 s |
| Búsquedas web sin resultado o con error | 10 de 35 | 10 de 26 | 23 de 53 |

| Diferencia, 70 preguntas | EM (IC 95 %) | F1 (IC 95 %) | Gana / pierde | McNemar |
|---|---|---|---|---|
| E-019 menos E-009 | -1,43 (-12,86 a 10,00) | -0,50 (-11,71 a 10,40) | 8 / 9 | p = 1,00 |
| E-019 menos E-008 | +8,57 (-2,86 a 20,00) | +11,21 (0,08 a 22,26) | 11 / 5 | p = 0,21 |

No se han analizado los fallos de test pregunta a pregunta, para no sacar mejoras del test.

### Limitaciones
- **Preguntas reutilizadas:** las 140 de train ya se habían usado. Antes de fijar el criterio se sabía que quitar solo el Validator de E-012 daba 99 aciertos y 3 falsos aceptados, y que en E-010 y E-011 añadía 3 y 4 falsos aceptados. Además, se elige la mejor de dos versiones, así que la mejora en train puede ser optimista.
- **Test ya usado:** las 70 preguntas se evaluaron antes en E-001, E-002, E-008, E-009 y en configuraciones anteriores del agente único.
- **Web:** en E-018 fallaron 8 de 42 búsquedas en vivo, y en E-012, 49 de 116. En test, la primera recuperación de E-019 solo coincide con la de E-008 y con la de E-009 en 45 de 70 preguntas. Parte de las diferencias puede venir de ahí.
- **Ajustes distintos en test:** E-019 usa 4.096 tokens de entrada, y E-008 y E-009, 3.072. No debería influir, porque ninguna de las tres cortó entradas.
- **Una sola ejecución** de cada versión. Los intervalos no recogen la variación entre ejecuciones.

### Conclusión
El criterio elige la versión de dos agentes, Extractor y Synthesizer, que queda como definitiva. En train mejora a la de cinco con menos de la mitad de llamadas. En test la mejora va en la misma dirección, pero no es concluyente en EM. No hay diferencia clara de aciertos con el agente único, que sigue siendo más barato: la versión de dos agentes hace 2,4 veces más llamadas y tarda 3 veces más. Que no haya diferencia clara no demuestra que acierten lo mismo.

## E-020: recálculo de Gemma 4 E4B
No es una ejecución nueva. Corrige las métricas de `notebooks/gemma4_comparison.ipynb`, calculadas con respuestas mal extraídas.

**El fallo.** La función que extraía la respuesta dejó pegadas las marcas de fin de turno, como en `12%<turn|>`, y el EM las contaba como error. Afecta a 53 de las 70 respuestas del modelo base y a las 70 del fine-tuned.

**La corrección.** `scripts/experiments/recalculate_gemma4_e4b.py` se queda con lo anterior a la primera marca `<turn|>` y vuelve a evaluar, sin modelo ni GPU. Los archivos originales no cambian. La extracción del notebook también está corregida, pero no se ha vuelto a ejecutar. Para repetirlo hace falta otra carpeta de salida, porque reutiliza `base_predictions.json` y `base_metrics.json` si ya existen.

### Configuración de la ejecución original
- **Según `run_status.json`:** `google/gemma-4-E4B-it`, contextos de `fallback_v3`, prompt `controlled_one_reasoning`, 96 tokens de salida, semilla 42 y 1 época de entrenamiento.
- **Según el notebook:** QLoRA de 4 bits. Su introducción dice 3 épocas, pero el código y `run_status.json` dicen 1.
- **Datos:** 70 preguntas, 60 respondibles y 10 no respondibles.
- **Fecha, commit, revisión del modelo y versiones de las librerías:** [SIN VERIFICAR].

### Resultados

| Medida | Base, publicado | Base, corregido | Fine-tuned, publicado | Fine-tuned, corregido |
|---|---|---|---|---|
| EM / F1, total | 4,29 / 20,15 | 54,29 / 59,81 | 0,00 / 18,89 | 78,57 / 84,10 |
| EM / F1, respondibles | 5,00 / 23,50 | 61,67 / 68,11 | 0,00 / 22,04 | 75,00 / 81,44 |
| EM / F1, no respondibles | 0,00 / 0,00 | 10,00 / 10,00 | 0,00 / 0,00 | 100,00 / 100,00 |
| Falsos aceptados | 10 de 10 | 9 de 10, 6 de ellos `<empty>` | 10 de 10 | 0 de 10 |

### Limitaciones
- **La cifra de la base es provisional.** 17 de sus 70 respuestas se guardaron sin marca de fin; 8 de ellas agotaron los 96 tokens. El extractor pudo perder la respuesta y dejar solo texto posterior, así que no se sabe si lo guardado es la respuesta. Es una inferencia: el texto original del modelo no se guardó. Si las 17 fueran fallos, el EM sería 50,00, y si fueran aciertos, 74,29.
- **`<empty>`:** el modelo base lo escribe en 9 respuestas, y aquí cuenta como texto. Contándolo como abstención, el EM de la base sería 62,86, el F1, 68,38, y los falsos aceptados, 3 de 10.
- **Los dos supuestos son independientes.** Combinados, el EM de la base estaría entre 58,57 y 82,86. El máximo supera al fine-tuned (78,57): con estos datos no se puede decir cuánto mejora el ajuste.
- **Otra partición:** no son las 70 preguntas de test de E-001, E-002, E-008, E-009 y E-019, que tienen 54 respondibles y 16 no respondibles. No se puede comparar directamente con los agentes.
- **Una sola ejecución**, sin intervalos de confianza.
