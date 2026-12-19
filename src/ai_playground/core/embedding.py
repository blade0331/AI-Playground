from pathlib import Path
from typing import Sequence

import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer


class TransformerEmbeddings:
    """Sentence embeddings from a packaged Sentence Transformers model.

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
        if not (self.model_path / "modules.json").is_file():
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
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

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

        embeddings = self.model.encode(
            texts,
            batch_size=effective_batch_size,
            convert_to_tensor=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        ).cpu()

        if convert_to_numpy:
            return embeddings.numpy()
        return embeddings
