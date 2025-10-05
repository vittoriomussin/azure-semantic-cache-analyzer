import numpy as np
from abc import ABC, abstractmethod
from typing import List
from sentence_transformers import SentenceTransformer

class EmbeddingModel(ABC):
    """
    Abstract base class for embedding models.
    """
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Embeds a list of texts.

        Args:
            texts: A list of strings to embed.

        Returns:
            A numpy array of embeddings.
        """
        pass

class SentenceTransformerEmbeddingModel(EmbeddingModel):
    """
    An embedding model that uses the sentence-transformers library.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Embeds a list of texts using a SentenceTransformer model.

        Args:
            texts: A list of strings to embed.

        Returns:
            A numpy array of embeddings.
        """
        return self.model.encode(texts, convert_to_numpy=True)