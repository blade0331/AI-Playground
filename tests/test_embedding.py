"""Embedder interface, checked without loading a real model (no torch download or GPU needed)."""

import numpy as np

from ai_playground.core.embedding import Embedder, TransformerEmbeddings


class StubModel:
    def encode(self, texts, **kwargs):
        import torch
        return torch.ones(len(texts), 3, dtype=torch.float64)


def stub_embeddings() -> TransformerEmbeddings:
    emb = object.__new__(TransformerEmbeddings)
    emb.model, emb.model_name, emb.embedding_dim = StubModel(), "stub", 3
    emb.batch_size, emb.normalize = 4, True
    return emb


def test_transformer_embeddings_satisfies_the_protocol():
    assert isinstance(stub_embeddings(), Embedder)


def test_embed_returns_float32_rows():
    vectors = stub_embeddings().embed(["a", "b"])
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32


def test_any_class_with_the_same_shape_is_an_embedder():
    """An API-backed embedder needs no inheritance from TransformerEmbeddings."""
    class ApiEmbedder:
        model_name, embedding_dim = "api-model", 8

        def embed(self, texts):
            return np.zeros((len(texts), 8), dtype=np.float32)

    assert isinstance(ApiEmbedder(), Embedder)
