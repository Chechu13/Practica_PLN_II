"""Advanced local retrieval strategies used by the RAG fine-tuning sweep.

All strategies expose retrieve(question) and return the same dictionary contract
as the existing retrievers. The module deliberately has no extra dependencies:
BM25 and Reciprocal Rank Fusion are implemented locally.

Query-generation strategies support an optional Hugging Face causal model through
RAG_QUERY_GENERATOR_MODEL. Without it, deterministic query transformations are
used so experiments remain reproducible and do not load a second LLM in VRAM.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

import torch

from src.retrieval.v2.context_retriever import ContextRetriever


_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
    "did", "do", "does", "for", "from", "how", "in", "is", "it",
    "of", "on", "or", "that", "the", "their", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with",
}


def _tokens(text: str) -> list[str]:
    return [
        token.lower()
        for token in _TOKEN_RE.findall(text or "")
        if token.lower() not in _STOPWORDS and len(token) > 1
    ]


def _load_index(index_path: str, device: Any = "cpu") -> dict[str, Any]:
    index = torch.load(index_path, map_location="cpu", weights_only=True)
    return {
        "context_ids": index["context_ids"],
        "contexts": index["contexts"],
        "metadata": index.get("metadata") or [{} for _ in index["contexts"]],
    }


def _result(candidate: dict[str, Any], strategy: str, **extra: Any) -> dict[str, Any]:
    return {
        "context": candidate.get("context", ""),
        "context_id": candidate.get("context_id"),
        "score": float(candidate.get("score", 0.0)),
        "source": candidate.get("source", "local"),
        "retrieval": strategy,
        "metadata": candidate.get("metadata", {}),
        **extra,
    }


class BM25Index:
    """Small-corpus BM25 implementation (Okapi variant)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(_tokens(doc)) for doc in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        self.document_frequency: Counter[str] = Counter()
        for counts in self.term_counts:
            self.document_frequency.update(counts.keys())

    def scores(self, query: str) -> list[float]:
        terms = _tokens(query)
        n_docs = len(self.documents)
        output = [0.0] * n_docs
        for term in terms:
            df = self.document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for index, counts in enumerate(self.term_counts):
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                length_norm = self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / max(1e-9, self.avg_length)
                )
                output[index] += idf * (
                    frequency * (self.k1 + 1) / (frequency + length_norm)
                )
        return output

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        scores = self.scores(query)
        return sorted(
            enumerate(scores), key=lambda item: item[1], reverse=True
        )[:max(0, top_k)]


class _CorpusRetriever:
    def __init__(
        self, index_path: str, device: Any = None, use_semantic: bool = True
    ):
        self.index = _load_index(index_path)
        self.ids = self.index["context_ids"]
        self.contexts = self.index["contexts"]
        self.metadata = self.index["metadata"]
        self.bm25 = BM25Index(self.contexts)
        self.semantic = (
            ContextRetriever(index_path, device=device, use_cross_encoder=False)
            if use_semantic else None
        )

    def _candidate(self, index: int, score: float, **extra: Any) -> dict[str, Any]:
        metadata = self.metadata[index]
        return {
            "context_id": self.ids[index],
            "context": self.contexts[index],
            "source": metadata.get("source", self.ids[index]),
            "metadata": metadata,
            "score": float(score),
            **extra,
        }

    def bm25_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return [
            self._candidate(index, score)
            for index, score in self.bm25.search(query, top_k)
        ]

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self.semantic is None:
            raise RuntimeError("La búsqueda semántica no está inicializada.")
        return self.semantic.search(query, top_k=top_k, candidate_k=top_k)


class BM25Retriever(_CorpusRetriever):
    def __init__(self, index_path: str, device: Any = None):
        super().__init__(index_path, device, use_semantic=False)

    def retrieve(self, question: str) -> dict[str, Any]:
        candidates = self.bm25_search(question, 1)
        return _result(candidates[0], "bm25") if candidates else _result({}, "bm25")


class HybridRRF(_CorpusRetriever):
    """Fuse lexical and dense rankings using Reciprocal Rank Fusion."""

    def __init__(self, index_path: str, device: Any = None, rrf_k: int = 60):
        super().__init__(index_path, device)
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        lexical = self.bm25_search(query, top_k)
        dense = self.semantic_search(query, top_k)
        fused: dict[str, dict[str, Any]] = {}
        for ranking in (lexical, dense):
            for rank, candidate in enumerate(ranking, start=1):
                key = str(candidate["context_id"])
                if key not in fused:
                    fused[key] = {**candidate, "score": 0.0}
                fused[key]["score"] += 1.0 / (self.rrf_k + rank)
        return sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:top_k]

    def retrieve(self, question: str) -> dict[str, Any]:
        candidates = self.search(question, 1)
        return _result(candidates[0], "hybrid_rrf") if candidates else _result({}, "hybrid_rrf")


class HybridReranker(HybridRRF):
    """RRF candidate generation followed by a Cross-Encoder reranking stage."""

    def __init__(self, index_path: str, device: Any = None, candidate_k: int = 12):
        super().__init__(index_path, device)
        self.candidate_k = candidate_k
        self.reranker = ContextRetriever(
            index_path, device=device, embedder=self.semantic.embedder,
            use_cross_encoder=True
        )

    def retrieve(self, question: str) -> dict[str, Any]:
        candidates = self.search(question, self.candidate_k)
        if not candidates:
            return _result({}, "hybrid_rerank")
        reranked = self.reranker._rerank(question, candidates)
        best = reranked[0]
        return _result(
            best, "hybrid_rerank",
            cross_encoder_score=best.get("cross_encoder_score"),
        )


class _QueryTransformRetriever(_CorpusRetriever):
    def _variants(self, question: str) -> list[str]:
        terms = _tokens(question)
        variants = [question]
        if terms:
            variants.append(" ".join(terms))
            if len(terms) > 3:
                variants.append(" ".join(terms[:max(2, len(terms) // 2)]))
        return list(dict.fromkeys(variants))


class MultiQueryRetriever(_QueryTransformRetriever):
    """Retrieve over deterministic query reformulations and fuse by RRF."""

    def retrieve(self, question: str) -> dict[str, Any]:
        fused: dict[str, dict[str, Any]] = {}
        for query in self._variants(question):
            for rank, candidate in enumerate(self.semantic_search(query, 5), start=1):
                key = str(candidate["context_id"])
                if key not in fused:
                    fused[key] = {**candidate, "score": 0.0}
                fused[key]["score"] += 1.0 / (60 + rank)
        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        if not ranked:
            return _result({}, "multi_query")
        return _result(
            ranked[0], "multi_query", query_variants=self._variants(question)
        )


class HyDERetriever(_QueryTransformRetriever):
    """HyDE-style dense retrieval.

    Set RAG_QUERY_GENERATOR_MODEL to a local/Hugging Face causal LM to generate
    a hypothetical passage. If unset, use a transparent deterministic pseudo-
    passage from query terms (no hidden model download or GPU allocation).
    """

    def __init__(self, index_path: str, device: Any = None):
        super().__init__(index_path, device)
        self.generator_name = os.getenv("RAG_QUERY_GENERATOR_MODEL")
        self._generator = None

    def _hypothetical_document(self, question: str) -> str:
        if not self.generator_name:
            terms = " ".join(_tokens(question))
            return f"Relevant information about {terms}. The document describes {terms}."
        if self._generator is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.generator_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.generator_name, device_map="cpu"
            )
            self._generator = (tokenizer, model)
        tokenizer, model = self._generator
        prompt = (
            "Write a concise factual reference passage that could answer this "
            f"question. Do not mention uncertainty.\nQuestion: {question}\nPassage:"
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(
            **inputs, max_new_tokens=100, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def retrieve(self, question: str) -> dict[str, Any]:
        hypothetical = self._hypothetical_document(question)
        candidates = self.semantic_search(hypothetical, 5)
        return _result(
            candidates[0], "hyde",
            hypothetical_document=hypothetical,
            generator_model=self.generator_name or "deterministic-pseudo-document",
        ) if candidates else _result({}, "hyde")


class IterativeRetriever(_QueryTransformRetriever):
    """Two-pass retrieval: use first-pass evidence terms to refine the query."""

    def retrieve(self, question: str) -> dict[str, Any]:
        first = self.semantic_search(question, 3)
        if not first:
            return _result({}, "iterative")
        evidence_terms = [
            term for term, _ in Counter(_tokens(first[0]["context"])).most_common(8)
        ]
        refined_query = question + " " + " ".join(evidence_terms[:5])
        second = self.semantic_search(refined_query, 5)
        if not second:
            return _result(first[0], "iterative", refined_query=refined_query)
        # Prefer the second-pass result, but retain the first if refinement
        # collapses onto a clearly weaker semantic match.
        selected = second[0] if second[0]["score"] >= first[0]["score"] else first[0]
        return _result(selected, "iterative", refined_query=refined_query, passes=2)


class ParentChildRetriever(_CorpusRetriever):
    """Retrieve sentence-sized children, then return their complete parent doc."""

    def __init__(self, index_path: str, device: Any = None):
        super().__init__(index_path, device, use_semantic=False)
        self.children: list[tuple[int, str]] = []
        for parent_index, document in enumerate(self.contexts):
            sentences = re.split(r"(?<=[.!?])\s+", document)
            for sentence in sentences:
                if len(_tokens(sentence)) >= 4:
                    self.children.append((parent_index, sentence))
        self.child_index = BM25Index([sentence for _, sentence in self.children])

    def retrieve(self, question: str) -> dict[str, Any]:
        if not self.children:
            return _result({}, "parent_child")
        ranked = self.child_index.search(question, 1)
        if not ranked or ranked[0][1] <= 0:
            return _result({}, "parent_child")
        child_position, score = ranked[0]
        parent_index, matched_sentence = self.children[child_position]
        candidate = self._candidate(parent_index, score, matched_sentence=matched_sentence)
        return _result(candidate, "parent_child", matched_sentence=matched_sentence)


class ContextualCompressionRetriever(_CorpusRetriever):
    """Retrieve candidates and retain only sentences overlapping query terms."""

    def retrieve(self, question: str) -> dict[str, Any]:
        candidates = self.semantic_search(question, 5)
        if not candidates:
            return _result({}, "context_compression")
        query_terms = set(_tokens(question))
        best = candidates[0]
        sentences = re.split(r"(?<=[.!?])\s+", best["context"])
        selected = [
            sentence for sentence in sentences
            if query_terms.intersection(_tokens(sentence))
        ]
        compressed = " ".join(selected) or best["context"]
        return _result(
            {**best, "context": compressed},
            "context_compression",
            original_context=best["context"],
            compression_ratio=round(len(compressed) / max(1, len(best["context"])), 4),
        )


class AgenticRetriever(_CorpusRetriever):
    """Lightweight retrieval router selecting lexical, dense or hybrid search."""

    def __init__(self, index_path: str, device: Any = None):
        super().__init__(index_path, device)

    def retrieve(self, question: str) -> dict[str, Any]:
        terms = _tokens(question)
        has_identifier = any(any(char.isdigit() for char in term) for term in terms)
        if has_identifier or len(terms) <= 4:
            candidates = self.bm25_search(question, 1)
            route = "bm25"
        elif len(terms) >= 12:
            lexical = self.bm25_search(question, 5)
            dense = self.semantic_search(question, 5)
            fused: dict[str, dict[str, Any]] = {}
            for ranking in (lexical, dense):
                for rank, candidate in enumerate(ranking, start=1):
                    key = str(candidate["context_id"])
                    if key not in fused:
                        fused[key] = {**candidate, "score": 0.0}
                    fused[key]["score"] += 1.0 / (60 + rank)
            candidates = sorted(
                fused.values(), key=lambda item: item["score"], reverse=True
            )[:1]
            route = "hybrid"
        else:
            candidates = self.semantic_search(question, 1)
            route = "semantic"
        if not candidates:
            return _result({}, "agentic", selected_route=route)
        return _result(candidates[0], "agentic", selected_route=route)
