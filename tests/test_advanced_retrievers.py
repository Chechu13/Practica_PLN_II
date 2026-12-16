"""Tests for advanced lexical and hierarchical retrievers."""

import torch

from src.retrieval.advanced_retrievers import (
    BM25Index,
    BM25Retriever,
    ParentChildRetriever,
)


def _write_index(path, contexts):
    torch.save(
        {
            "context_ids": [f"doc-{index}" for index in range(len(contexts))],
            "contexts": contexts,
            "metadata": [{"source": f"source-{index}"} for index in range(len(contexts))],
            "embeddings": torch.zeros((len(contexts), 2)),
            "model_name": "unused-in-lexical-tests",
            "model_revision": "unused",
        },
        path,
    )


def test_bm25_ranks_document_with_matching_terms_first():
    index = BM25Index([
        "The heart pumps blood through the body.",
        "A database stores structured information.",
    ])

    ranked = index.search("heart pumps blood", top_k=2)

    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]


def test_bm25_retriever_returns_standard_context_payload(tmp_path):
    index_path = tmp_path / "contexts.pt"
    _write_index(
        index_path,
        [
            "The heart pumps blood through the body.",
            "A database stores structured information.",
        ],
    )

    result = BM25Retriever(str(index_path)).retrieve("heart pumps blood")

    assert result["context_id"] == "doc-0"
    assert result["source"] == "source-0"
    assert result["retrieval"] == "bm25"
    assert result["context"] == "The heart pumps blood through the body."


def test_parent_child_returns_full_parent_and_matched_sentence(tmp_path):
    index_path = tmp_path / "contexts.pt"
    parent = (
        "A database stores structured information. "
        "The heart pumps blood through the circulatory system. "
        "The system supplies oxygen to tissues."
    )
    _write_index(index_path, [parent])

    result = ParentChildRetriever(str(index_path)).retrieve("heart pumps blood")

    assert result["context"] == parent
    assert "heart pumps blood" in result["matched_sentence"]
    assert result["retrieval"] == "parent_child"
