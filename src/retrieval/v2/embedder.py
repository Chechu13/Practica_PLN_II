import torch
from torch.nn import functional
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
DEFAULT_MODEL_REVISION = "b207367332321f8e44f96e224ef15bc607f4dbf0"


class Embedder:
    """
    Bi-encoder único para todo el sistema (índice local y web).

    - Se carga una sola vez y se comparte entre los recuperadores.
    - Devuelve vectores de representación normalizados (coseno = producto escalar).
    """

    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        model_revision=DEFAULT_MODEL_REVISION,
        device=None,
        max_length=512,
    ):
        self.model_name = model_name
        self.model_revision = model_revision
        self.max_length = max_length

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=model_revision,
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            revision=model_revision,
        ).to(self.device)

        self.model.eval()

    @staticmethod
    def _pool(model_output, attention_mask):
        """Calcula el promedio con máscara y aplica normalización L2."""
        token_embeddings = model_output.last_hidden_state

        mask = (
            attention_mask
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )

        pooled = (
            token_embeddings * mask
        ).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        return functional.normalize(pooled, dim=1)

    def encode(self, texts, batch_size=32):
        """
        Codifica una lista de textos. Devuelve un tensor [N, dim] en CPU.
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return torch.empty(0)

        outputs = []

        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            batch = {k: v.to(self.device) for k, v in batch.items()}

            with torch.no_grad():
                model_output = self.model(**batch)
                outputs.append(
                    self._pool(model_output, batch["attention_mask"]).cpu()
                )

        return torch.cat(outputs)
    