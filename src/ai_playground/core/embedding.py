import logging
import time
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    """What retrieval code depends on, so local and API embedding models are interchangeable.

    ``embed`` returns a float32 array of shape ``[len(texts), embedding_dim]``. Rows are
    L2-normalized when the implementation says so, which makes dot product equal cosine.
    ``model_name`` belongs in index metadata: vectors from different models must never
    be compared, so an index built with one model is invalid for another.
    """

    model_name: str
    embedding_dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class TransformerEmbeddings:
    """Sentence embeddings from a packaged Sentence Transformers model. Implements ``Embedder``.

    Downloads the complete model pipeline into the project's ``models``
    directory on first use, then loads it from that local copy on later runs.
    The packaged pipeline controls tokenization, transformer inference,
    pooling, and any model-specific output modules.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        models_dir: str | Path | None = None,
        device: str | None = None,
        max_length: int = 256,
        batch_size: int = 32,
        normalize: bool = True,
    ):
        self.model_name = model_name
        # Resolve the default from this file rather than the process working
        # directory so the class works when imported by other mini-projects.
        project_root = Path(__file__).resolve().parents[3]
        self.models_dir = Path(models_dir) if models_dir else project_root / "models"
        self.model_path = self.models_dir / model_name.replace("/", "--")
        self.max_length = max_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # modules.json identifies a Sentence Transformers pipeline; checking
        # only config.json would miss the packaged pooling and other modules.
        start = time.perf_counter()
        downloaded = not (self.model_path / "modules.json").is_file()
        if downloaded:
            logger.info("embedding.download", extra={"model": model_name, "path": str(self.model_path)})
            self.models_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=self.model_name,
                local_dir=str(self.model_path),
            )

        self.model = SentenceTransformer(
            str(self.model_path),
            device=self.device,
        )
        self.model.max_seq_length = max_length
        # Renamed in newer sentence-transformers; keep the old name for older installs.
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.embedding_dim = get_dim()
        logger.info("embedding.loaded", extra={
            "model": model_name, "device": self.device, "dim": self.embedding_dim,
            "downloaded": downloaded, "load_ms": round((time.perf_counter() - start) * 1000, 1),
        })

    @torch.inference_mode()
    def encode(
        self,
        texts: str | Sequence[str],
        batch_size: int | None = None,
        convert_to_numpy: bool = False,
    ):
        """Generate one sentence embedding per input text.

        Args:
            texts: Single string or sequence of strings.
            batch_size: Optional batch size override.
            convert_to_numpy: Return NumPy instead of a Torch tensor.

        Returns:
            Tensor or NumPy array of shape ``[num_texts, embedding_dim]``.
        """
        if isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)

        if not texts:
            raise ValueError("Input texts cannot be empty.")
        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All inputs must be strings.")

        effective_batch_size = self.batch_size if batch_size is None else batch_size
        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        start = time.perf_counter()
        embeddings = self.model.encode(
            texts,
            batch_size=effective_batch_size,
            convert_to_tensor=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        ).cpu()
        logger.debug("embedding.encode", extra={
            "model": self.model_name, "count": len(texts),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        })

        if convert_to_numpy:
            return embeddings.numpy()
        return embeddings

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """``Embedder`` interface: float32 NumPy array, one row per text."""
        return self.encode(texts, convert_to_numpy=True).astype(np.float32, copy=False)
