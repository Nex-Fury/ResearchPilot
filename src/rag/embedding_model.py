
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self):
        # Use CPU to avoid competing with Ollama for GPU memory.
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

    def generate_embeddings(self, texts):

        if not texts:
            raise ValueError("Text list cannot be empty")

        embeddings = self.model.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings

