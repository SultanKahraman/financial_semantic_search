# Sentence-BERT Encoder
# Wrapper for sentence-transformers models (all-MiniLM-L6-v2)

import sys
from pathlib import Path
from typing import List, Union, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config
from models.base_encoder import BaseEncoder


class SBERTEncoder(BaseEncoder):
    """
    Sentence-BERT encoder using sentence-transformers library.
    
    Uses all-MiniLM-L6-v2 by default, which produces 384-dimensional
    embeddings optimized for semantic similarity.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_seq_length: Optional[int] = None
    ):
        """
        Args:
            model_name: HuggingFace model identifier (default: all-MiniLM-L6-v2)
            device: Device to use ("cuda", "cpu", or None for auto)
            max_seq_length: Maximum sequence length
        """
        config = get_config()
        model_name = model_name or config.model.sbert_model_name
        super().__init__(model_name, device)
        
        self.max_seq_length = max_seq_length or config.model.max_seq_length
        self._embedding_dim = config.model.sbert_dim
    
    def load(self) -> "SBERTEncoder":
        """Load the Sentence-BERT model"""
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self._model.max_seq_length = self.max_seq_length
        self._embedding_dim = self._model.get_sentence_embedding_dimension()
        return self
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode texts into embeddings using Sentence-BERT.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: L2 normalize embeddings
        
        Returns:
            Numpy array of embeddings (n_texts, 384)
        """
        if not self.is_loaded:
            self.load()
        
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_queries(
        self,
        queries: Union[str, List[str]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Encode query texts.
        
        For SBERT, query encoding is the same as document encoding.
        """
        return self.encode(queries, batch_size=batch_size, show_progress=False)
    
    def save(self, path: str) -> None:
        """Save the fine-tuned model to disk"""
        if not self.is_loaded:
            raise ValueError("Model not loaded. Nothing to save.")
        self._model.save(path)
    
    def load_from_path(self, path: str) -> "SBERTEncoder":
        """Load a fine-tuned model from disk"""
        self._model = SentenceTransformer(path, device=self.device)
        self._model.max_seq_length = self.max_seq_length
        self._embedding_dim = self._model.get_sentence_embedding_dimension()
        return self
    
    def get_sentence_transformer(self) -> SentenceTransformer:
        """Get the underlying SentenceTransformer model for training"""
        if not self.is_loaded:
            self.load()
        return self._model


class FineTunedSBERTEncoder(SBERTEncoder):
    """
    Fine-tuned Sentence-BERT encoder.
    
    Loads from a saved checkpoint rather than HuggingFace.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        max_seq_length: Optional[int] = None
    ):
        """
        Args:
            checkpoint_path: Path to saved fine-tuned model
            device: Device to use
            max_seq_length: Maximum sequence length
        """
        super().__init__(
            model_name=checkpoint_path,
            device=device,
            max_seq_length=max_seq_length
        )
        self.checkpoint_path = checkpoint_path
    
    def load(self) -> "FineTunedSBERTEncoder":
        """Load the fine-tuned model from checkpoint"""
        return self.load_from_path(self.checkpoint_path)


if __name__ == "__main__":
    # Test the encoder
    print("Loading Sentence-BERT encoder...")
    encoder = SBERTEncoder()
    encoder.load()
    
    print(f"Model: {encoder.model_name}")
    print(f"Embedding dimension: {encoder.embedding_dim}")
    print(f"Device: {encoder.device}")
    
    # Test encoding
    texts = [
        "Apple reports record quarterly revenue",
        "Federal Reserve raises interest rates by 25 basis points",
        "Tesla stock surges on strong delivery numbers",
        "Bitcoin reaches new all-time high"
    ]
    
    print(f"\nEncoding {len(texts)} texts...")
    embeddings = encoder.encode(texts, show_progress=False)
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Test similarity
    query = "Apple announces new iPhone sales figures"
    query_emb = encoder.encode(query, show_progress=False)
    
    print(f"\nQuery: '{query}'")
    print("Most similar:")
    for idx, score in encoder.most_similar(query_emb, embeddings, top_k=3):
        print(f"  {score:.4f}: {texts[idx]}")
