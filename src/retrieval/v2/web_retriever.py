import re

import torch
from ddgs import DDGS

from src.retrieval.v2.embedder import Embedder


class WebRetriever:
    """
    Recupera información desde Internet y vuelve a ordenar los
    fragmentos utilizando similitud semántica.

    La búsqueda web NO se considera automáticamente fiable.
    """

    # Umbral mínimo para aceptar un resultado web.
    MIN_WEB_SCORE = 0.45

    # Número de resultados que pedimos al buscador.
    SEARCH_RESULTS = 5

    def __init__(self, embedder=None, device=None):
        # Se recomienda pasar el mismo Embedder que usa el recuperador local.
        self.embedder = embedder or Embedder(device=device)

    @staticmethod
    def _clean_snippet(text):
        if not text:
            return ""

        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _has_useful_content(text):
        """
        Evita fragmentos demasiado cortos o prácticamente vacíos.
        """

        if not text:
            return False

        return len(re.findall(r"\b\w+\b", text)) >= 8

    def _rank_results(self, question, results):
        """
        Ordena los resultados web por similitud semántica
        con la pregunta.
        """

        valid_results = []

        for result in results:
            body = self._clean_snippet(result.get("body", ""))

            if not self._has_useful_content(body):
                continue

            valid_results.append(
                {
                    "title": result.get("title", ""),
                    "body": body,
                    "href": result.get("href", ""),
                }
            )

        if not valid_results:
            return []

        question_embedding = self.embedder.encode([question])
        snippet_embeddings = self.embedder.encode(
            [result["body"] for result in valid_results]
        )

        scores = torch.matmul(
            question_embedding,
            snippet_embeddings.T
        )[0]

        ranked = [
            {**result, "score": float(score)}
            for result, score in zip(valid_results, scores)
        ]

        ranked.sort(key=lambda x: x["score"], reverse=True)

        return ranked

    def search(self, question):
        """Consulta el buscador y devuelve los resultados sin puntuar."""
        with DDGS() as ddgs:
            return list(
                ddgs.text(question, max_results=self.SEARCH_RESULTS)
            )

    def retrieve(self, question):
        """
        Busca en Internet y devuelve solamente un contexto
        si encuentra un resultado suficientemente relevante.
        """

        try:
            results = self.search(question)

            if not results:
                return self._empty_result()

            ranked = self._rank_results(question, results)

            if not ranked:
                return self._empty_result()

            best = ranked[0]

            print(
                f"🌐 Mejor resultado web: "
                f"{best['score']:.3f} | {best['title']}"
            )

            if best["score"] < self.MIN_WEB_SCORE:
                print(
                    f"⚠️ Resultado web descartado: "
                    f"score {best['score']:.3f} < {self.MIN_WEB_SCORE}"
                )

                return self._empty_result()

            selected = ranked[:2]

            # El mismo formato de segmento que usa el recuperador local.
            chunks = [
                {
                    "context_id": item["href"],
                    "context": item["body"],
                    "source": item["href"],
                    "title": item["title"],
                    "score": item["score"],
                }
                for item in selected
            ]

            combined_context = "\n\n".join(
                f"Source: {item['title']}\n{item['body']}"
                for item in selected
            )

            return {
                "context": combined_context,
                "context_id": best["href"],
                "score": best["score"],
                "source": "web",
                "chunks": chunks,
                "sources": [item["href"] for item in selected],
            }

        except Exception as e:
            print(f"❌ Error en la búsqueda web de '{question}': {e}")

            return self._empty_result()

    @staticmethod
    def _empty_result():
        return {
            "context": "",
            "context_id": "none",
            "score": 0.0,
            "source": "none",
            "chunks": [],
            "sources": [],
        }
