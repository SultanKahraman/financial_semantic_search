# Base Encoder Interface
# Abstract base class for all embedding models

from abc import ABC, abstractmethod
from typing import List, Union, Optional
import numpy as np
import torch


class BaseEncoder(ABC):
    """
    Abstract base class for text encoders.
    
    All embedding models (SBERT, FinBERT) should inherit from this
    to ensure a consistent interface for encoding text.
    """
    
    def __init__(self, model_name: str, device: Optional[str] = None):
        """
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ("cuda" or "cpu")
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._embedding_dim: Optional[int] = None
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of output embeddings"""
        if self._embedding_dim is None:
            raise ValueError("Model not loaded. Call load() first.")
        return self._embedding_dim
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self._model is not None
    
    @abstractmethod
    def load(self) -> "BaseEncoder":
        """
        Load the model into memory.
        
        Returns:
            self for method chaining
        """
        pass
    
    @abstractmethod
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode text(s) into embeddings.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: L2 normalize embeddings
        
        Returns:
            Numpy array of shape (n_texts, embedding_dim)
        """
        pass
    
    @abstractmethod
    def encode_queries(
        self,
        queries: Union[str, List[str]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Encode query texts (may use different encoding than documents).
        
        Some models use asymmetric encoding for queries vs documents.
        Default implementation just calls encode().
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save the model to disk"""
        pass
    
    @abstractmethod
    def load_from_path(self, path: str) -> "BaseEncoder":
        """Load the model from a saved path"""
        pass
    
    def to(self, device: str) -> "BaseEncoder":
        """Move model to specified device"""
        self.device = device
        if self._model is not None:
            self._model = self._model.to(device)
        return self
    
    def similarity(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between two sets of embeddings.
        
        Args:
            embeddings1: First set of embeddings (n, dim)
            embeddings2: Second set of embeddings (m, dim)
        
        Returns:
            Similarity matrix of shape (n, m)
        """
        # Normalize
        norm1 = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
        norm2 = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        return np.dot(norm1, norm2.T)
    
    def most_similar(
        self,
        query_embedding: np.ndarray,
        corpus_embeddings: np.ndarray,
        top_k: int = 10
    ) -> List[tuple]:
        """
        Find most similar embeddings to query.
        
        Args:
            query_embedding: Query embedding (dim,) or (1, dim)
            corpus_embeddings: Corpus embeddings (n, dim)
            top_k: Number of results
        
        Returns:
            List of (index, similarity_score) tuples
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        similarities = self.similarity(query_embedding, corpus_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [(idx, similarities[idx]) for idx in top_indices]
    
    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded else "not loaded"
        return f"{self.__class__.__name__}(model='{self.model_name}', device='{self.device}', {status})"
