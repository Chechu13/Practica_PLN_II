import json
import os
import re

import torch
from torch.nn import functional

from src.retrieval.embedder import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    Embedder,
)

MODEL_REVISION = DEFAULT_MODEL_REVISION


class ContextRetriever:
    """
    Busca los contextos más relevantes para una pregunta.

    La puntuación combina:
    - similitud semántica mediante embeddings
    - un pequeño bonus léxico para términos poco frecuentes

    Importante:
    el score NO es una probabilidad. Es una métrica de relevancia.
    """

    def __init__(self, index_path, device=None, embedder=None):
        index = torch.load(
            index_path,
            map_location="cpu",
            weights_only=True
        )

        self.context_ids = index["context_ids"]
        self.contexts = index["contexts"]

        # Metadatos opcionales (fuente, sección...). Los índices antiguos
        # no los tienen, así que se rellenan vacíos.
        self.metadata = index.get("metadata") or [
            {} for _ in self.contexts
        ]

        self.embeddings = functional.normalize(
            index["embeddings"].float(),
            dim=1
        )

        self.model_name = index["model_name"]
        self.model_revision = index.get("model_revision", MODEL_REVISION)

        # Embedder compartido. Si no se pasa uno, se crea con el modelo
        # con el que se construyó el índice.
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
            # Embeddings de modelos distintos no son comparables.
            raise ValueError(
                f"El embedder ({embedder.model_name}@"
                f"{embedder.model_revision}) no coincide con el del índice "
                f"({self.model_name}@{self.model_revision})."
            )

        self.embedder = embedder

        # Frecuencia de términos para detectar palabras relativamente
        # específicas de una pregunta.
        self.term_document_frequency = {}

        for context in self.contexts:
            terms = set(
                re.findall(
                    r"[a-zA-ZÀ-ÿ]{4,}",
                    context.lower()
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
            encoding="utf-8"
        ) as contexts_file:
            raw_contexts = json.load(contexts_file)

        embedder = Embedder(
            model_name=model_name,
            model_revision=model_revision,
            device=device,
            max_length=max_length,
        )

        texts = [item["text"] for item in raw_contexts]

        # Cualquier campo extra del JSON (source, section, ...) se guarda
        # como metadato para poder citar la fuente después.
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
            "context_ids": [item["id"] for item in raw_contexts],
            "contexts": texts,
            "metadata": metadata,
            "embeddings": embedder.encode(texts, batch_size=batch_size),
        }

        os.makedirs(
            os.path.dirname(os.path.abspath(index_path)),
            exist_ok=True
        )

        torch.save(index, index_path)

        return index

    def search(self, question, top_k=3):
        """
        Devuelve los top_k contextos más relevantes.
        """

        question_embedding = self.embedder.encode([question])

        # Similitud semántica.
        semantic_scores = torch.matmul(
            question_embedding,
            self.embeddings.T
        )[0]

        # Términos relativamente raros de la pregunta.
        query_terms = {
            term
            for term in re.findall(
                r"[a-zA-ZÀ-ÿ]{4,}",
                question.lower()
            )
            if self.term_document_frequency.get(term, 0) <= 5
        }

        lexical_bonus = torch.tensor(
            [
                0.15
                if query_terms.intersection(
                    set(re.findall(r"[a-zA-ZÀ-ÿ]{4,}", context.lower()))
                )
                else 0.0
                for context in self.contexts
            ],
            dtype=semantic_scores.dtype,
        )

        scores = semantic_scores + lexical_bonus

        values, indices = torch.topk(
            scores,
            k=min(top_k, len(self.context_ids))
        )

        results = []

        for value, idx in zip(values, indices):
            idx = int(idx)
            metadata = self.metadata[idx]

            results.append(
                {
                    "context_id": self.context_ids[idx],
                    "context": self.contexts[idx],
                    "source": metadata.get("source", self.context_ids[idx]),
                    "metadata": metadata,
                    "score": float(value),
                    "semantic_score": float(semantic_scores[idx]),
                    "lexical_bonus": float(lexical_bonus[idx]),
                }
            )

        return results

    def retrieve(self, question):
        """
        Mantiene compatibilidad con el código antiguo.
        Devuelve únicamente el mejor resultado.
        """

        return self.search(question, top_k=1)[0]
