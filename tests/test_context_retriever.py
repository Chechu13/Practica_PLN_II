from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as functional

from src.retrieval.context_retriever import ContextRetriever
from src.retrieval.embedder import Embedder


def make_retriever():
    retriever = ContextRetriever.__new__(ContextRetriever)
    retriever.context_ids = ["a", "b", "c"]
    retriever.contexts = [
        "The capital of France is Paris.",
        "Berlin is the capital of Germany.",
        "Paris has museums and historic buildings.",
    ]
    retriever.embeddings = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.2],
    ])
    retriever.model_name = "dummy"
    retriever.model_revision = "dummy-revision"
    retriever.metadata = [{}, {}, {}]
    retriever.embedder = Mock()
    retriever.embedder.encode.return_value = torch.tensor([[1.0, 0.0]])
    retriever.term_document_frequency = {
        "capital": 2,
        "france": 1,
        "paris": 2,
    }
    return retriever


def test_embedder_pool_uses_attention_mask_and_normalizes():
    model_output = Mock()
    model_output.last_hidden_state = torch.tensor([[
        [1.0, 0.0],
        [0.0, 1.0],
        [100.0, 100.0],
    ]])
    attention_mask = torch.tensor([[1, 1, 0]])

    result = Embedder._pool(model_output, attention_mask)
    expected = functional.normalize(torch.tensor([[0.5, 0.5]]), dim=1)

    assert torch.allclose(result, expected)


def test_embedder_pool_all_padding_is_finite():
    model_output = Mock()
    model_output.last_hidden_state = torch.zeros((1, 2, 3))
    attention_mask = torch.zeros((1, 2), dtype=torch.long)

    assert torch.isfinite(Embedder._pool(model_output, attention_mask)).all()


def test_search_combines_semantic_and_lexical_scores():
    retriever = make_retriever()
    results = retriever.search("France capital", top_k=2)

    assert len(results) == 2
    assert results[0]["context_id"] == "a"
    assert results[0]["score"] == pytest.approx(1.15)
    assert results[0]["semantic_score"] == pytest.approx(1.0)
    assert results[0]["lexical_bonus"] == pytest.approx(0.15)
    retriever.embedder.encode.assert_called_once_with(["France capital"])


@pytest.mark.parametrize("top_k", [1, 2, 3, 20])
def test_search_respects_top_k(top_k):
    retriever = make_retriever()
    assert len(retriever.search("question", top_k=top_k)) == min(top_k, 3)


def test_retrieve_returns_best_result():
    retriever = make_retriever()
    assert retriever.retrieve("France capital")["context_id"] == "a"


def test_search_empty_index_returns_empty_list():
    retriever = make_retriever()
    retriever.context_ids = []
    retriever.contexts = []
    retriever.embeddings = torch.empty((0, 2))

    assert retriever.search("question") == []


def test_build_index_batches_and_saves_tiny_corpus(temp_json, tmp_path):
    path = temp_json("contexts.json", [
        {"id": "one", "text": "First context"},
        {"id": "two", "text": "Second context"},
    ])
    output = tmp_path / "nested" / "index.pt"

    embedder = Mock()
    embedder.encode.return_value = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])

    with patch(
        "src.retrieval.context_retriever.Embedder",
        return_value=embedder,
    ) as embedder_class:
        index = ContextRetriever.build_index(
            path,
            output,
            model_name="dummy",
            device="cpu",
            batch_size=1,
        )

    embedder_class.assert_called_once()
    embedder.encode.assert_called_once_with(
        ["First context", "Second context"],
        batch_size=1,
    )
    assert index["context_ids"] == ["one", "two"]
    assert index["contexts"] == ["First context", "Second context"]
    assert index["embeddings"].shape == (2, 3)
    assert output.exists()
    saved_index = torch.load(output, map_location="cpu", weights_only=True)
    assert saved_index["model_name"] == "dummy"
