"""Historical and current retriever variants for controlled Qwen comparisons.

The legacy classes preserve the historical implementations, including their
original model-loading path (without the shared Embedder abstraction).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from ddgs import DDGS
from transformers import AutoModel, AutoTokenizer


RETRIEVER_CHOICES = (
    "context_current",
    "context_legacy",
    "fallback_current",
    "fallback_legacy",
)


class LegacyContextRetriever:
    """Historical ContextRetriever implementation (before the Embedder refactor)."""

    def __init__(self, index_path, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        index = torch.load(index_path, map_location="cpu", weights_only=True)
        self.context_ids = index["context_ids"]
        self.contexts = index["contexts"]
        self.embeddings = functional.normalize(index["embeddings"].float(), dim=1)
        self.model_name = index["model_name"]
        self.term_document_frequency = {}
        for context in self.contexts:
            for term in set(re.findall(r"[a-zA-ZÀ-ÿ]{4,}", context.lower())):
                self.term_document_frequency[term] = (
                    self.term_document_frequency.get(term, 0) + 1
                )
        # Deliberately mirrors the historical code: no Embedder wrapper and no
        # explicit model revision passed to Hugging Face.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    @classmethod
    def build_index(
        cls,
        contexts_path,
        index_path,
        model_name="sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        device=None,
        batch_size=32,
        max_length=512,
    ):
        device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        with open(contexts_path, encoding="utf-8") as contexts_file:
            raw_contexts = json.load(contexts_file)

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()
        texts = [item["text"] for item in raw_contexts]
        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.no_grad():
                embeddings.append(cls._encode_batch(model, batch).cpu())

        index = {
            "model_name": model_name,
            "context_ids": [item["id"] for item in raw_contexts],
            "contexts": texts,
            "embeddings": torch.cat(embeddings),
        }
        os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
        torch.save(index, index_path)
        return index

    @staticmethod
    def _encode_batch(model, batch):
        outputs = model(**batch)
        token_embeddings = outputs.last_hidden_state
        mask = (
            batch["attention_mask"]
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )
        pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(
            min=1e-9
        )
        return functional.normalize(pooled, dim=1)

    def search(self, question, top_k=1):
        encoded = self.tokenizer(
            [question],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            question_embedding = self._encode_batch(self.model, encoded).cpu()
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
                "context_id": self.context_ids[index],
                "context": self.contexts[index],
                "score": float(value),
                "semantic_score": float(semantic_scores[index]),
            }
            for value, index in zip(values, indices)
        ]

    def retrieve(self, question):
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
    preserve_existing_context: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve missing contexts, optionally preserving dataset-provided FIT context.

    Historical protocol: FIT keeps its original context and retrieves only when
    it is empty; TEST always retrieves and replaces the provided context.
    """
    index_path = Path(index_path)
    cache_root = Path(cache_root or "results/retrieval_cache")
    index_hash = _fingerprint(index_path)

    needs_retrieval = [
        i for i, sample in enumerate(samples)
        if not (preserve_existing_context and str(sample.get("context") or "").strip())
    ]
    questions = [str(samples[i]["question"]) for i in needs_retrieval]
    question_hash = hashlib.sha256(
        json.dumps(questions, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    policy = "original_first" if preserve_existing_context else "retrieval_only"
    cache_path = (
        cache_root
        / retriever_name
        / f"{split}_{policy}_{index_hash[:12]}_{question_hash}.json"
    )

    retrievals = []
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            payload.get("questions") == questions
            and payload.get("policy") == policy
            and len(payload.get("retrievals", [])) == len(needs_retrieval)
        ):
            retrievals = payload["retrievals"]

    if len(retrievals) != len(needs_retrieval):
        retriever = build_retriever(retriever_name, index_path, device=device)
        retrievals = []
        for position, sample_index in enumerate(needs_retrieval, start=1):
            sample = samples[sample_index]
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
            if position % 25 == 0 or position == len(needs_retrieval):
                print(
                    f"Retrieval {retriever_name} ({split}): "
                    f"{position}/{len(needs_retrieval)}",
                    flush=True,
                )

        payload = {
            "retriever": retriever_name,
            "split": split,
            "policy": policy,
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

    by_index = dict(zip(needs_retrieval, retrievals))
    enriched = []
    for i, sample in enumerate(samples):
        if i in by_index:
            enriched.append({**sample, **by_index[i]})
        else:
            # Do not overwrite or retrieve a non-empty dataset context during FIT.
            enriched.append({
                **sample,
                "context_id": sample.get("context_id", "dataset"),
                "retrieval_score": None,
                "retrieval_source": "original",
                "retrieval_type": "original_context",
                "retrieval_sources": [],
                "retrieval_margin": None,
            })
    return enriched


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
            for source in ("original", "local", "web", "none")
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
