# FinBERT Encoder
# Wrapper for yiyanghkust/finbert-tone with mean pooling for sentence embeddings

import sys
from pathlib import Path
from typing import List, Union, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config
from models.base_encoder import BaseEncoder


class FinBERTEncoder(BaseEncoder):
    """
    FinBERT encoder for financial text embeddings.
    
    Uses yiyanghkust/finbert-tone with mean pooling to produce
    768-dimensional sentence embeddings.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        pooling_strategy: str = "mean"
    ):
        """
        Args:
            model_name: HuggingFace model identifier (default: yiyanghkust/finbert-tone)
            device: Device to use ("cuda", "cpu", or None for auto)
            max_seq_length: Maximum sequence length
            pooling_strategy: Pooling strategy ("mean", "cls", "max")
        """
        config = get_config()
        model_name = model_name or config.model.finbert_model_name
        super().__init__(model_name, device)
        
        self.max_seq_length = max_seq_length or config.model.max_seq_length
        self._embedding_dim = config.model.finbert_dim
        self.pooling_strategy = pooling_strategy
        
        self._tokenizer = None
    
    def load(self) -> "FinBERTEncoder":
        """Load the FinBERT model and tokenizer"""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model = self._model.to(self.device)
        self._model.eval()
        
        # Get actual embedding dimension from model
        self._embedding_dim = self._model.config.hidden_size
        
        return self
    
    def _mean_pooling(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply mean pooling to token embeddings.
        
        Args:
            token_embeddings: (batch, seq_len, hidden_dim)
            attention_mask: (batch, seq_len)
        
        Returns:
            Sentence embeddings (batch, hidden_dim)
        """
        # Expand attention mask to match embeddings shape
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Sum embeddings where mask is 1
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
        
        # Count non-padding tokens
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        
        # Average
        return sum_embeddings / sum_mask
    
    def _cls_pooling(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """Extract CLS token embedding"""
        return token_embeddings[:, 0, :]
    
    def _max_pooling(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply max pooling to token embeddings"""
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size())
        
        # Set padding tokens to large negative value
        token_embeddings[mask_expanded == 0] = -1e9
        
        return torch.max(token_embeddings, dim=1)[0]
    
    def _pool(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply the configured pooling strategy"""
        if self.pooling_strategy == "mean":
            return self._mean_pooling(token_embeddings, attention_mask)
        elif self.pooling_strategy == "cls":
            return self._cls_pooling(token_embeddings)
        elif self.pooling_strategy == "max":
            return self._max_pooling(token_embeddings, attention_mask)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode texts into embeddings using FinBERT.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: L2 normalize embeddings
        
        Returns:
            Numpy array of embeddings (n_texts, 768)
        """
        if not self.is_loaded:
            self.load()
        
        if isinstance(texts, str):
            texts = [texts]
        
        all_embeddings = []
        
        # Process in batches
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding", unit="batch")
        
        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt"
                )
                
                # Move to device
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                
                # Forward pass
                outputs = self._model(**encoded)
                
                # Pool token embeddings to sentence embeddings
                embeddings = self._pool(
                    outputs.last_hidden_state,
                    encoded["attention_mask"]
                )
                
                # Normalize if requested
                if normalize:
                    embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
                
                all_embeddings.append(embeddings.cpu().numpy())
        
        return np.vstack(all_embeddings)
    
    def encode_queries(
        self,
        queries: Union[str, List[str]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Encode query texts.
        
        For FinBERT, query encoding is the same as document encoding.
        """
        return self.encode(queries, batch_size=batch_size, show_progress=False)
    
    def save(self, path: str) -> None:
        """Save the fine-tuned model to disk"""
        if not self.is_loaded:
            raise ValueError("Model not loaded. Nothing to save.")
        
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        self._model.save_pretrained(save_path)
        self._tokenizer.save_pretrained(save_path)
        
        # Save pooling config
        import json
        config_path = save_path / "encoder_config.json"
        with open(config_path, "w") as f:
            json.dump({
                "pooling_strategy": self.pooling_strategy,
                "max_seq_length": self.max_seq_length
            }, f)
    
    def load_from_path(self, path: str) -> "FinBERTEncoder":
        """Load a fine-tuned model from disk"""
        import json
        
        load_path = Path(path)
        
        # Load pooling config if exists
        config_path = load_path / "encoder_config.json"
        if config_path.exists():
            with open(config_path, "r") as f:
                saved_config = json.load(f)
                self.pooling_strategy = saved_config.get("pooling_strategy", "mean")
                self.max_seq_length = saved_config.get("max_seq_length", self.max_seq_length)
        
        self._tokenizer = AutoTokenizer.from_pretrained(load_path)
        self._model = AutoModel.from_pretrained(load_path)
        self._model = self._model.to(self.device)
        self._model.eval()
        
        self._embedding_dim = self._model.config.hidden_size
        
        return self
    
    def get_model_and_tokenizer(self):
        """Get the underlying model and tokenizer for training"""
        if not self.is_loaded:
            self.load()
        return self._model, self._tokenizer


class FineTunedFinBERTEncoder(FinBERTEncoder):
    """
    Fine-tuned FinBERT encoder.
    
    Loads from a saved checkpoint rather than HuggingFace.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        max_seq_length: Optional[int] = None,
        pooling_strategy: str = "mean"
    ):
        """
        Args:
            checkpoint_path: Path to saved fine-tuned model
            device: Device to use
            max_seq_length: Maximum sequence length
            pooling_strategy: Pooling strategy
        """
        super().__init__(
            model_name=checkpoint_path,
            device=device,
            max_seq_length=max_seq_length,
            pooling_strategy=pooling_strategy
        )
        self.checkpoint_path = checkpoint_path
    
    def load(self) -> "FineTunedFinBERTEncoder":
        """Load the fine-tuned model from checkpoint"""
        return self.load_from_path(self.checkpoint_path)


if __name__ == "__main__":
    # Test the encoder
    print("Loading FinBERT encoder...")
    encoder = FinBERTEncoder()
    encoder.load()
    
    print(f"Model: {encoder.model_name}")
    print(f"Embedding dimension: {encoder.embedding_dim}")
    print(f"Device: {encoder.device}")
    print(f"Pooling: {encoder.pooling_strategy}")
    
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
