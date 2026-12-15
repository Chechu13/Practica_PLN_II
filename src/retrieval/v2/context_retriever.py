
import json
import os
import re

import torch
from torch.nn import functional
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .embedder import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    Embedder,
)

MODEL_REVISION = DEFAULT_MODEL_REVISION


class ContextRetriever:
    """
    Busca los contextos más relevantes para una pregunta.

    La recuperación combina:
    - Similitud semántica mediante Bi-Encoder.
    - Una pequeña bonificación léxica para términos poco frecuentes.
    - Reordenación opcional mediante Cross-Encoder.

    Importante:
    Las puntuaciones no son probabilidades, sino métricas de relevancia.
    """

    def __init__(
        self,
        index_path,
        device=None,
        embedder=None,
        use_cross_encoder=True,
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        index = torch.load(
            index_path,
            map_location="cpu",
            weights_only=True,
        )

        self.context_ids = index["context_ids"]
        self.contexts = index["contexts"]

        # Metadatos opcionales.
        self.metadata = index.get("metadata") or [
            {} for _ in self.contexts
        ]

        self.embeddings = functional.normalize(
            index["embeddings"].float(),
            dim=1,
        )

        self.model_name = index["model_name"]
        self.model_revision = index.get(
            "model_revision",
            MODEL_REVISION,
        )

        # Inicialización del Bi-Encoder.
        if embedder is None:
            embedder = Embedder(
                model_name=self.model_name,
                model_revision=self.model_revision,
                device=device,
            )
        elif (
            embedder.model_name != self.model_name
            or embedder.model_revision != self.model_revision
        ):
            raise ValueError(
                f"El embedder ({embedder.model_name}@"
                f"{embedder.model_revision}) no coincide con el del índice "
                f"({self.model_name}@{self.model_revision})."
            )

        self.embedder = embedder

        # Inicialización opcional del Cross-Encoder.
        self.use_cross_encoder = use_cross_encoder

        self.cross_encoder_tokenizer = None
        self.cross_encoder_model = None

        self.cross_encoder_device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.use_cross_encoder:
            self.cross_encoder_tokenizer = (
                AutoTokenizer.from_pretrained(cross_encoder_model)
            )

            self.cross_encoder_model = (
                AutoModelForSequenceClassification.from_pretrained(
                    cross_encoder_model
                )
            )

            self.cross_encoder_model.to(
                self.cross_encoder_device
            )

            self.cross_encoder_model.eval()

        # Frecuencia de términos para detectar palabras específicas.
        self.term_document_frequency = {}

        for context in self.contexts:
            terms = set(
                re.findall(
                    r"[a-zA-ZÀ-ÿ]{4,}",
                    context.lower(),
                )
            )

            for term in terms:
                self.term_document_frequency[term] = (
                    self.term_document_frequency.get(term, 0) + 1
                )

    @classmethod
    def build_index(
        cls,
        contexts_path,
        index_path,
        model_name=DEFAULT_MODEL_NAME,
        device=None,
        batch_size=32,
        max_length=512,
        model_revision=DEFAULT_MODEL_REVISION,
    ):
        with open(
            contexts_path,
            encoding="utf-8",
        ) as contexts_file:
            raw_contexts = json.load(contexts_file)

        embedder = Embedder(
            model_name=model_name,
            model_revision=model_revision,
            device=device,
            max_length=max_length,
        )

        texts = [
            item["text"]
            for item in raw_contexts
        ]

        # Guardar los campos adicionales como metadatos.
        metadata = [
            {
                key: value
                for key, value in item.items()
                if key not in ("id", "text")
            }
            for item in raw_contexts
        ]

        index = {
            "model_name": model_name,
            "model_revision": model_revision,
            "context_ids": [
                item["id"]
                for item in raw_contexts
            ],
            "contexts": texts,
            "metadata": metadata,
            "embeddings": embedder.encode(
                texts,
                batch_size=batch_size,
            ),
        }

        os.makedirs(
            os.path.dirname(os.path.abspath(index_path)),
            exist_ok=True,
        )

        torch.save(index, index_path)

        return index

    def _rerank(self, question, candidates):
        """
        Reordena los candidatos mediante un Cross-Encoder.

        Evalúa conjuntamente la pregunta y cada contexto.
        """

        if not candidates:
            return []

        if not getattr(self, "use_cross_encoder", False):
            return candidates

        pairs = [
            (question, candidate["context"])
            for candidate in candidates
        ]

        encoded = self.cross_encoder_tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        )

        encoded = {
            key: value.to(self.cross_encoder_device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            outputs = self.cross_encoder_model(**encoded)
            scores = outputs.logits.squeeze(-1)

        for candidate, score in zip(candidates, scores):
            candidate["cross_encoder_score"] = score.item()

        return sorted(
            candidates,
            key=lambda candidate: candidate["cross_encoder_score"],
            reverse=True,
        )

    def search(
        self,
        question,
        top_k=3,
        candidate_k=5,
    ):
        """
        Devuelve los contextos más relevantes.

        1. Recupera candidatos mediante Bi-Encoder.
        2. Calcula una bonificación léxica.
        3. Opcionalmente, reordena los candidatos mediante Cross-Encoder.

        Args:
            question: Pregunta del usuario.
            top_k: Número de resultados finales.
            candidate_k: Número de candidatos iniciales para el Cross-Encoder.

        Returns:
            Lista de contextos ordenados por relevancia.
        """

        if not self.context_ids or top_k <= 0:
            return []

        # 1. Generar el vector de representación de la pregunta.
        question_embedding = self.embedder.encode([question])

        # 2. Calcular similitud semántica.
        semantic_scores = torch.matmul(
            question_embedding,
            self.embeddings.T,
        )[0]

        # 3. Identificar términos relativamente raros.
        query_terms = {
            term
            for term in re.findall(
                r"[a-zA-ZÀ-ÿ]{4,}",
                question.lower(),
            )
            if self.term_document_frequency.get(term, 0) <= 5
        }

        # 4. Calcular la bonificación léxica.
        lexical_bonus = torch.tensor(
            [
                0.15
                if query_terms.intersection(
                    set(
                        re.findall(
                            r"[a-zA-ZÀ-ÿ]{4,}",
                            context.lower(),
                        )
                    )
                )
                else 0.0
                for context in self.contexts
            ],
            dtype=semantic_scores.dtype,
        )

        scores = semantic_scores + lexical_bonus

        # 5. Determinar cuántos candidatos recuperar.
        use_cross_encoder = getattr(
            self,
            "use_cross_encoder",
            False,
        )

        retrieval_k = (
            candidate_k
            if use_cross_encoder
            else top_k
        )

        retrieval_k = min(
            retrieval_k,
            len(self.context_ids),
        )

        # 6. Recuperar los mejores candidatos del Bi-Encoder.
        values, indices = torch.topk(
            scores,
            k=retrieval_k,
        )

        candidates = []

        for value, idx in zip(values, indices):
            idx = int(idx)
            metadata = self.metadata[idx]

            candidates.append(
                {
                    "context_id": self.context_ids[idx],
                    "context": self.contexts[idx],
                    "source": metadata.get(
                        "source",
                        self.context_ids[idx],
                    ),
                    "metadata": metadata,
                    "score": float(value),
                    "semantic_score": float(semantic_scores[idx]),
                    "lexical_bonus": float(lexical_bonus[idx]),
                }
            )

        # 7. Reordenar mediante Cross-Encoder si está activado.
        reranked_candidates = self._rerank(
            question,
            candidates,
        )

        # 8. Devolver los mejores resultados.
        return reranked_candidates[:top_k]

    def retrieve(self, question):
        """
        Mantiene compatibilidad con el código antiguo.

        Devuelve únicamente el mejor resultado.
        """

        results = self.search(
            question,
            top_k=1,
        )

        if not results:
            return None

        return results[0]