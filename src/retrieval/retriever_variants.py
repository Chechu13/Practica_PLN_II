"""Historical and current retriever variants for controlled Qwen comparisons.

Legacy definitions reproduce the September 2026 retrieval behaviour while reusing
the current index and embedding model. This isolates retrieval-policy changes
from changes in model weights, index contents and dependency versions.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from ddgs import DDGS

from src.retrieval.embedder import DEFAULT_MODEL_REVISION, Embedder


RETRIEVER_CHOICES = (
    "context_current",
    "context_legacy",
    "fallback_current",
    "fallback_legacy",
)


class LegacyContextRetriever:
    """Pre-October ContextRetriever: cosine similarity + 0.5 lexical bonus."""

    def __init__(self, index_path: str | Path, device: str | torch.device | None = None):
        index = torch.load(index_path, map_location="cpu", weights_only=True)
        self.context_ids = index["context_ids"]
        self.contexts = index["contexts"]
        self.embeddings = torch.nn.functional.normalize(
            index["embeddings"].float(), dim=1
        )
        self.model_name = index["model_name"]
        self.model_revision = index.get("model_revision")
        self.embedder = Embedder(
            model_name=self.model_name,
            model_revision=self.model_revision or DEFAULT_MODEL_REVISION,
            device=device,
        )
        self.term_document_frequency: dict[str, int] = {}
        for context in self.contexts:
            for term in set(re.findall(r"[a-zA-ZÀ-ÿ]{4,}", context.lower())):
                self.term_document_frequency[term] = (
                    self.term_document_frequency.get(term, 0) + 1
                )

    def search(self, question: str, top_k: int = 1) -> list[dict[str, Any]]:
        question_embedding = self.embedder.encode([question])
        semantic_scores = torch.matmul(question_embedding, self.embeddings.T)[0]
        query_terms = {
            term
            for term in re.findall(r"[a-zA-ZÀ-ÿ]{4,}", question.lower())
            if self.term_document_frequency.get(term, 0) <= 5
        }
        lexical_bonus = torch.tensor(
            [
                0.5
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
            scores, k=min(top_k, len(self.context_ids))
        )
        return [
            {
                "context_id": self.context_ids[int(idx)],
                "context": self.contexts[int(idx)],
                "score": float(value),
                "semantic_score": float(semantic_scores[int(idx)]),
                "lexical_bonus": float(lexical_bonus[int(idx)]),
            }
            for value, idx in zip(values, indices)
        ]

    def retrieve(self, question: str) -> dict[str, Any]:
        return self.search(question, top_k=1)[0]


class LegacyFallbackRetriever:
    """September 2026 fallback: local threshold, then raw DuckDuckGo snippets."""

    LOCAL_THRESHOLD = 0.60

    def __init__(self, index_path: str | Path, device: str | torch.device | None = None):
        self.local_retriever = LegacyContextRetriever(index_path, device=device)

    def retrieve(self, question: str) -> dict[str, Any]:
        local = self.local_retriever.retrieve(question)
        if local["score"] >= self.LOCAL_THRESHOLD:
            return {
                **local,
                "source": "local",
                "retrieval": "local",
                "sources": [],
                "chunks": [],
            }

        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(question, max_results=2))
            if results:
                context = " ".join(
                    str(result.get("body", "")).strip()
                    for result in results
                    if result.get("body")
                ).strip()
                if context:
                    return {
                        "context": context,
                        "context_id": results[0].get("href", "none"),
                        "score": 1.0,
                        "source": "web",
                        "retrieval": "web",
                        "sources": [
                            result.get("href", "")
                            for result in results
                            if result.get("href")
                        ],
                        "chunks": [],
                    }
        except Exception as exc:  # noqa: BLE001 - reproduce historical fallback behaviour
            print(f"Error en la búsqueda web de '{question}': {exc}")

        # Historical behaviour retained the local context even below threshold.
        return {
            **local,
            "source": "local",
            "retrieval": "local_fallback_after_web_miss",
            "sources": [],
            "chunks": [],
        }

    @property
    def context_ids(self):
        return self.local_retriever.context_ids


def build_retriever(
    name: str,
    index_path: str | Path,
    device: str | torch.device | None = None,
):
    if name not in RETRIEVER_CHOICES:
        raise ValueError(
            f"Retrievers permitidos: {', '.join(RETRIEVER_CHOICES)}"
        )
    if name == "context_legacy":
        return LegacyContextRetriever(index_path, device=device)
    if name == "fallback_legacy":
        return LegacyFallbackRetriever(index_path, device=device)

    if name == "context_current":
        from src.retrieval.context_retriever import ContextRetriever

        return ContextRetriever(index_path, device=device)
    from src.retrieval.fallback_retriever import FallbackRetriever

    return FallbackRetriever(index_path, device=device)


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retrieve_samples_cached(
    samples: list[dict[str, Any]],
    retriever_name: str,
    index_path: str | Path,
    split: str,
    device: str | torch.device | None = None,
    cache_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve by question and persist snapshots for reproducible comparisons."""
    index_path = Path(index_path)
    cache_root = Path(cache_root or "results/retrieval_cache")
    index_hash = _fingerprint(index_path)
    questions = [str(sample["question"]) for sample in samples]
    question_hash = hashlib.sha256(
        json.dumps(questions, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = (
        cache_root
        / retriever_name
        / f"{split}_{index_hash[:12]}_{question_hash}.json"
    )

    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("questions") == questions:
            retrievals = payload["retrievals"]
            return [
                {**sample, **retrieval}
                for sample, retrieval in zip(samples, retrievals)
            ]

    retriever = build_retriever(retriever_name, index_path, device=device)
    retrievals = []
    for position, sample in enumerate(samples, start=1):
        result = retriever.retrieve(str(sample["question"]))
        retrievals.append(
            {
                "context": result.get("context", "") or "",
                "context_id": result.get("context_id", "none"),
                "retrieval_score": float(result.get("score", 0.0) or 0.0),
                "retrieval_source": (
                    result.get("source")
                    if result.get("source") in {"local", "web", "none"}
                    else "local"
                    if retriever_name.startswith("context_")
                    else "none"
                ),
                "retrieval_type": result.get(
                    "retrieval",
                    "local" if retriever_name.startswith("context_") else "unknown",
                ),
                "retrieval_sources": result.get("sources", []),
                "retrieval_margin": result.get("margin"),
            }
        )
        if position % 25 == 0 or position == len(samples):
            print(
                f"Retrieval {retriever_name} ({split}): "
                f"{position}/{len(samples)}",
                flush=True,
            )

    payload = {
        "retriever": retriever_name,
        "split": split,
        "index_sha256": index_hash,
        "question_sha256": question_hash,
        "questions": questions,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "retrievals": retrievals,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return [{**sample, **retrieval} for sample, retrieval in zip(samples, retrievals)]



def save_retrieval_stats(
    fit_samples: list[dict[str, Any]],
    test_samples: list[dict[str, Any]],
    output_path: str | Path,
) -> dict[str, Any]:
    """Save retrieval-source diagnostics alongside each trained model."""
    def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
        sources = Counter(
            sample.get("retrieval_source", "unknown") for sample in samples
        )
        types = Counter(
            sample.get("retrieval_type", "unknown") for sample in samples
        )
        scores = [
            float(sample["retrieval_score"])
            for sample in samples
            if sample.get("retrieval_score") is not None
        ]
        total = len(samples)
        source_counts = {
            source: sources.get(source, 0)
            for source in ("local", "web", "none")
        }
        return {
            "total": total,
            "source_counts": source_counts,
            "source_percentages": {
                key: round(count / total * 100, 2) if total else 0.0
                for key, count in source_counts.items()
            },
            "retrieval_type_counts": dict(types),
            "mean_score": sum(scores) / len(scores) if scores else None,
        }

    payload = {
        "fit": summarize(fit_samples),
        "test": summarize(test_samples),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload
