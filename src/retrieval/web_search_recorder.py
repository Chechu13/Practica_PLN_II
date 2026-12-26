"""Registro de las búsquedas web, con caché en disco opcional para desarrollo."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable


# Con tantos fallos seguidos lo que falla es el buscador, no las preguntas.
MAX_CONSECUTIVE_FAILURES = 10


class WebSearchOutage(RuntimeError):
    """El buscador ha dejado de funcionar y la ejecución no es válida."""


class CachedSearchError(RuntimeError):
    """Reproduce una búsqueda que terminó en error cuando se hizo en vivo."""


class WebSearchRecorder:
    """Envuelve la función de búsqueda y anota cada consulta.

    Sin ``cache_path`` todas las búsquedas se hacen en vivo y no se lee ni se
    escribe ningún archivo: es el modo obligatorio en test. Con ``cache_path``
    se reutilizan los resultados ya obtenidos para la misma consulta. Se guardan
    los resultados en bruto, así que la puntuación y los umbrales del retriever
    se aplican igual en los dos casos.

    Con ``cache_failures`` también se guardan las búsquedas vacías o con error,
    para que dos ejecuciones reciban lo mismo ante la misma consulta. Si una
    pasada se anula por fallo del buscador, hay que empezar con otra caché: los
    fallos de la avería quedan guardados y se reproducirían.
    """

    def __init__(
        self,
        search: Callable[[str], list[dict[str, Any]]],
        cache_path: Path | None = None,
        cache_failures: bool = False,
    ) -> None:
        self.search = search
        self.cache_path = cache_path
        self.cache_failures = cache_failures
        self.cache: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.consecutive_failures = 0
        if cache_path is not None and cache_path.is_file():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def __call__(self, query: str) -> list[dict[str, Any]]:
        if query in self.cache:
            entry = self.cache[query]
            # network_seconds es lo que tardó en su día, para poder estimar
            # la latencia sin caché; en esta ejecución no se ha esperado.
            error = entry.get("error")
            self._record(
                query, True, entry["network_seconds"], entry["results"], error=error
            )
            if error:
                raise CachedSearchError(error)
            return entry["results"]

        started = time.perf_counter()
        try:
            results = self.search(query)
        except Exception as error:
            seconds = round(time.perf_counter() - started, 4)
            self._record(query, False, seconds, [], error=repr(error))
            self.consecutive_failures += 1
            if self.cache_failures:
                self._save(query, seconds, [], error=repr(error))
            raise
        seconds = round(time.perf_counter() - started, 4)
        self._record(query, False, seconds, results)
        self.consecutive_failures = 0 if results else self.consecutive_failures + 1
        if results or self.cache_failures:
            self._save(query, seconds, results)
        return results

    def _save(
        self,
        query: str,
        network_seconds: float,
        results: list[dict[str, Any]],
        error: str | None = None,
    ) -> None:
        """Guarda la búsqueda en la caché, si hay."""
        if self.cache_path is None:
            return
        entry: dict[str, Any] = {
            "network_seconds": network_seconds, "results": results
        }
        if error:
            entry["error"] = error
        self.cache[query] = entry
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _record(
        self,
        query: str,
        from_cache: bool,
        network_seconds: float,
        results: list[dict[str, Any]],
        error: str | None = None,
    ) -> None:
        self.events.append({
            "query": query,
            "from_cache": from_cache,
            "network_seconds": network_seconds,
            "n_results": len(results),
            "error": error,
        })

    def check_outage(self) -> None:
        """Lanza un error si se ha alcanzado el máximo de fallos seguidos.

        Solo cuentan las búsquedas en vivo: un acierto de la caché no dice nada
        sobre el estado del buscador, así que ni suma ni reinicia la racha.
        """
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise WebSearchOutage(
                f"{self.consecutive_failures} búsquedas web en vivo seguidas sin "
                "resultado o con error."
            )

    def take_events(self) -> list[dict[str, Any]]:
        """Devuelve las búsquedas anotadas y vacía el registro."""
        events, self.events = self.events, []
        return events
