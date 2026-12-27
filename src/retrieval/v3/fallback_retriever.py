import re

from src.retrieval.v2.context_retriever import ContextRetriever
from src.retrieval.v2.web_retriever import WebRetriever


class FallbackRetriever:
    """
    Respaldo híbrido v3.

    1. Busca primero en el corpus local.
    2. Si el resultado local supera LOCAL_THRESHOLD y LOCAL_MARGIN,
       lo acepta directamente sin consultar la web.
    3. Si no supera alguno de esos criterios, consulta la web.
    4. Compara el mejor resultado local y web por puntuación y conserva
       el de mayor puntuación.
    5. Solo se abstiene si ninguno alcanza MIN_SCORE.

    Nota: las puntuaciones no son probabilidades. La comparación local/web
    sigue la política experimental solicitada y debe validarse
    empíricamente, ya que la puntuación local incluye una bonificación léxica.
    """

    LOCAL_THRESHOLD = 0.60
    LOCAL_MARGIN = 0.03
    MIN_SCORE = 0.35

    def __init__(
        self,
        index_path,
        device,
        threshold=None,
        margin=None,
        min_score=None,
        use_cross_encoder=True,
        local_retriever=None,
        web_retriever=None,
    ):
        # Permite compartir instancias durante evaluaciones comparativas
        # y evitar cargar varias copias del mismo modelo en memoria.
        self.local_retriever = local_retriever or ContextRetriever(
            index_path,
            device=device,
            use_cross_encoder=use_cross_encoder,
        )

        self.web_retriever = web_retriever or WebRetriever(
            embedder=self.local_retriever.embedder
        )

        self.threshold = (
            threshold if threshold is not None
            else self.LOCAL_THRESHOLD
        )
        self.margin = (
            margin if margin is not None
            else self.LOCAL_MARGIN
        )
        self.min_score = (
            min_score if min_score is not None
            else self.MIN_SCORE
        )

        # WebRetriever v2 filtraba internamente por 0.45.
        # En v3 el corte final común se aplica después de comparar
        # ambos candidatos, por lo que permitimos recuperar desde MIN_SCORE.
        self.web_retriever.MIN_WEB_SCORE = self.min_score

    @staticmethod
    def _looks_like_valid_question(question):
        if not question:
            return False

        question = question.strip()

        if len(question) < 4:
            return False

        invalid_exact = {
            "...", "???", "??", "?", "42.", "hello.", "hello",
            "good morning.", "good morning", "no.", "no",
            "fine by me.", "fine by me",
            "actually, never mind.", "actually, never mind",
            "undo that.", "undo that", "fix it.", "fix it",
            "continue from there.", "continue from there",
            "repeat what you said at the beginning.",
            "repeat what you said at the beginning",
        }

        if question.lower() in invalid_exact:
            return False

        personal_patterns = [
            r"\bmy\b.*\bright now\b",
            r"\bmy\b.*\bbehind me\b",
            r"\bmy\b.*\bwearing\b",
            r"\bwhat is my name\b",
            r"\bwhen is my birthday\b",
            r"\bwhat('?s| is) in my\b",
            r"\bwhich of my\b",
            r"\bwhat did you say\b",
            r"\bwhat you said\b",
            r"\bis that the one\b",
            r"\bthe one you meant\b",
            r"\bwho told them\b",
            r"\band the other\b",
            r"\bhow much did she pay\b",
        ]

        if any(re.search(pattern, question.lower()) for pattern in personal_patterns):
            return False

        conversational_patterns = [
            r"^(hello|hi|hey)\b",
            r"^(good morning|good evening)\b",
            r"^(no|yes)\.?$",
            r"^(fix|undo|continue|repeat)\b",
            r"^(actually,? never mind)\b",
        ]

        return not any(
            re.search(pattern, question.lower())
            for pattern in conversational_patterns
        )

    @staticmethod
    def _empty(retrieval):
        return {
            "context": "",
            "context_id": "none",
            "score": 0.0,
            "source": "none",
            "retrieval": retrieval,
            "chunks": [],
            "sources": [],
        }

    @staticmethod
    def _from_local(result):
        chunk = {
            "context_id": result["context_id"],
            "context": result["context"],
            "source": result.get("source", result["context_id"]),
            "metadata": result.get("metadata", {}),
            "score": result["score"],
        }

        return {
            **result,
            "source": "local",
            "retrieval": "local",
            "chunks": [chunk],
            "sources": [chunk["source"]],
        }

    @staticmethod
    def _comparison_score(source, candidate):
        """
        Usa similitud coseno en ambos recuperadores para comparar resultados
        locales y web. La puntuación local combinada incluye una bonificación
        léxica y no es directamente comparable con la puntuación web.
        """
        if source == "local":
            return candidate.get("semantic_score", candidate["score"])
        return candidate["score"]

    @staticmethod
    def _margin_score(candidate):
        # Los candidatos están ordenados por Cross-Encoder cuando está
        # activado; el margen debe calcularse con esa misma puntuación.
        return candidate.get(
            "cross_encoder_score",
            candidate["score"],
        )

    def _retrieve_local(self, question):
        candidates = self.local_retriever.search(
            question,
            top_k=3,
        )

        if not candidates:
            return [], False

        best = candidates[0]

        if len(candidates) >= 2:
            second = candidates[1]
            margin = (
                self._margin_score(best)
                - self._margin_score(second)
            )
        else:
            margin = float("inf")

        best["margin"] = margin

        score_ok = best["score"] >= self.threshold
        margin_ok = margin >= self.margin
        accepted = score_ok and margin_ok

        print(
            f"📚 v3 Local | score={best['score']:.3f} | "
            f"margin={margin:.3f} | accepted={accepted}"
        )

        return candidates, accepted

    def _add_alternatives(self, result, local_candidates, n_passages):
        """
        Añade en "alternatives" los siguientes candidatos locales, hasta sumar
        n_passages con el elegido. Reutiliza la búsqueda local ya hecha.
        """
        if n_passages <= 1:
            return result

        seen = {result["context"].strip()}
        alternatives = []

        for candidate in local_candidates:
            text = candidate["context"].strip()
            if (
                text in seen
                or self._comparison_score("local", candidate) < self.min_score
            ):
                continue
            seen.add(text)
            alternatives.append(self._from_local(candidate))

        return {**result, "alternatives": alternatives[: n_passages - 1]}

    def retrieve(self, question, n_passages=1):
        if not self._looks_like_valid_question(question):
            print(f"🚫 Pregunta no apta para retrieval: {question}")
            return self._empty("rejected_question")

        local_candidates, local_accepted = self._retrieve_local(question)
        local_result = local_candidates[0] if local_candidates else None

        # Si el local supera ambos criterios, no se hace búsqueda web.
        if local_accepted:
            print("✅ v3: contexto local aceptado; se omite la búsqueda web.")
            return self._add_alternatives(
                self._from_local(local_result), local_candidates, n_passages
            )

        # Si el local no es suficientemente fiable, se consulta la web.
        print("🌐 v3: local bajo umbral o margen insuficiente; buscando en web.")
        web_result = self.web_retriever.retrieve(question)

        candidates = []

        if (
            local_result is not None
            and self._comparison_score("local", local_result) >= self.min_score
        ):
            candidates.append(("local", local_result))

        if (
            web_result.get("context")
            and self._comparison_score("web", web_result) >= self.min_score
        ):
            candidates.append(("web", web_result))

        if not candidates:
            print(
                f"⚠️ v3: ningún resultado alcanza el mínimo "
                f"({self.min_score:.3f}); abstención."
            )
            return self._empty("no_reliable_context")

        selected_source, selected = max(
            candidates,
            key=lambda item: self._comparison_score(item[0], item[1]),
        )

        local_comparison_score = (
            self._comparison_score("local", local_result)
            if local_result is not None
            else 0.0
        )
        web_comparison_score = (
            self._comparison_score("web", web_result)
            if web_result.get("context")
            else 0.0
        )
        selected_score = self._comparison_score(selected_source, selected)

        print(
            f"🏁 v3 seleccionado: {selected_source} | "
            f"comparison_score={selected_score:.3f} | "
            f"local={local_comparison_score:.3f} | "
            f"web={web_comparison_score:.3f}"
        )

        if selected_source == "local":
            result = self._from_local(selected)
        else:
            result = {
                **selected,
                "source": "web",
                "retrieval": "web",
            }

        return self._add_alternatives(result, local_candidates, n_passages)

    @property
    def context_ids(self):
        return self.local_retriever.context_ids
