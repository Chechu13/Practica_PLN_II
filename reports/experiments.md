# Registro de experimentos

Cada fila es una ejecución. Los resultados anteriores al 2026-12-26 están en `results/` y resumidos en el `README.md`; todavía no se han pasado a este registro.

Las predicciones y las cachés web de E-001 a E-007 solo están en local, porque contienen fragmentos de páginas web de terceros.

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

\* Con caché web: no se puede comparar con la latencia de test.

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
- **Partición:** son preguntas de train, con una sola ejecución por sistema. La versión nueva no se ha medido en test.

### Conclusión
Con los mismos ejemplos no se observa una diferencia clara de EM entre los dos sistemas. El agente único acierta más preguntas respondibles y los cinco agentes se abstienen mejor, pero ninguna de las dos diferencias es clara por separado. Los cinco agentes hacen 6,4 veces más llamadas y usan 2,8 veces más tokens de entrada sin mejorar el resultado total.
