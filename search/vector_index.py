# FAISS Vector Index
# Fast approximate nearest neighbor search for embeddings

import sys
from pathlib import Path
from typing import List, Tuple, Optional, Union
import numpy as np
import pickle

try:
    import faiss
except ImportError:
    faiss = None
    print("Warning: FAISS not installed. Install with: pip install faiss-cpu")

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config


class FAISSIndex:
    """
    FAISS-based vector index for fast similarity search.
    
    Supports both exact (Flat) and approximate (IVF) search.
    """
    
    def __init__(
        self,
        dimension: int,
        index_type: str = "flat",
        nlist: int = 1000,
        nprobe: int = 50,
        metric: str = "cosine"
    ):
        """
        Args:
            dimension: Embedding dimension
            index_type: "flat" (exact) or "ivf" (approximate)
            nlist: Number of clusters for IVF
            nprobe: Number of clusters to search in IVF
            metric: "cosine" or "l2"
        """
        if faiss is None:
            raise ImportError("FAISS not installed. Install with: pip install faiss-cpu")
        
        self.dimension = dimension
        self.index_type = index_type.lower()
        self.nlist = nlist
        self.nprobe = nprobe
        self.metric = metric.lower()
        
        self._index = None
        self._is_trained = False
        self._n_vectors = 0
    
    def _create_index(self) -> None:
        """Create the FAISS index"""
        if self.metric == "cosine":
            # For cosine similarity, normalize vectors and use inner product
            if self.index_type == "flat":
                self._index = faiss.IndexFlatIP(self.dimension)
            else:  # ivf
                quantizer = faiss.IndexFlatIP(self.dimension)
                self._index = faiss.IndexIVFFlat(
                    quantizer, self.dimension, self.nlist,
                    faiss.METRIC_INNER_PRODUCT
                )
        else:  # L2
            if self.index_type == "flat":
                self._index = faiss.IndexFlatL2(self.dimension)
            else:  # ivf
                quantizer = faiss.IndexFlatL2(self.dimension)
                self._index = faiss.IndexIVFFlat(
                    quantizer, self.dimension, self.nlist,
                    faiss.METRIC_L2
                )
        
        if self.index_type == "ivf":
            self._index.nprobe = self.nprobe
    
    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2 normalize vectors for cosine similarity"""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-8)
    
    def train(self, vectors: np.ndarray) -> None:
        """
        Train the index (required for IVF, no-op for Flat).
        
        Args:
            vectors: Training vectors (n, dimension)
        """
        if self._index is None:
            self._create_index()
        
        vectors = np.asarray(vectors, dtype=np.float32)
        
        if self.metric == "cosine":
            vectors = self._normalize(vectors)
        
        if self.index_type == "ivf":
            self._index.train(vectors)
        
        self._is_trained = True
    
    def add(self, vectors: np.ndarray) -> None:
        """
        Add vectors to the index.
        
        Args:
            vectors: Vectors to add (n, dimension)
        """
        if self._index is None:
            self._create_index()
        
        if self.index_type == "ivf" and not self._is_trained:
            raise ValueError("Index must be trained before adding vectors")
        
        vectors = np.asarray(vectors, dtype=np.float32)
        
        if self.metric == "cosine":
            vectors = self._normalize(vectors)
        
        self._index.add(vectors)
        self._n_vectors += len(vectors)
    
    def train_and_add(self, vectors: np.ndarray) -> None:
        """
        Train the index and add vectors in one step.
        
        Args:
            vectors: Vectors to train on and add
        """
        self.train(vectors)
        self.add(vectors)
    
    def search(
        self,
        query_vectors: np.ndarray,
        k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for nearest neighbors.
        
        Args:
            query_vectors: Query vectors (n_queries, dimension)
            k: Number of neighbors to return
        
        Returns:
            (distances, indices) - both of shape (n_queries, k)
        """
        if self._index is None or self._n_vectors == 0:
            raise ValueError("Index is empty. Add vectors first.")
        
        query_vectors = np.asarray(query_vectors, dtype=np.float32)
        
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        
        if self.metric == "cosine":
            query_vectors = self._normalize(query_vectors)
        
        distances, indices = self._index.search(query_vectors, k)
        
        # For cosine, convert inner product to similarity (already is for normalized)
        if self.metric == "cosine":
            # Inner product of normalized vectors = cosine similarity
            distances = distances  # Already in [-1, 1]
        
        return distances, indices
    
    def save(self, path: str) -> None:
        """Save the index to disk"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self._index, str(path))
        
        # Save metadata
        meta_path = path.with_suffix(".meta")
        with open(meta_path, "wb") as f:
            pickle.dump({
                "dimension": self.dimension,
                "index_type": self.index_type,
                "nlist": self.nlist,
                "nprobe": self.nprobe,
                "metric": self.metric,
                "n_vectors": self._n_vectors,
            }, f)
    
    def load(self, path: str) -> "FAISSIndex":
        """Load the index from disk"""
        path = Path(path)
        
        self._index = faiss.read_index(str(path))
        
        # Load metadata
        meta_path = path.with_suffix(".meta")
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
                self.dimension = meta["dimension"]
                self.index_type = meta["index_type"]
                self.nlist = meta["nlist"]
                self.nprobe = meta["nprobe"]
                self.metric = meta["metric"]
                self._n_vectors = meta["n_vectors"]
        
        if self.index_type == "ivf":
            self._index.nprobe = self.nprobe
        
        self._is_trained = True
        return self
    
    @property
    def n_vectors(self) -> int:
        return self._n_vectors
    
    @property
    def is_empty(self) -> bool:
        return self._n_vectors == 0


if __name__ == "__main__":
    if faiss is None:
        print("FAISS not installed. Skipping test.")
    else:
        print("Testing FAISSIndex...")
        
        # Create random embeddings
        np.random.seed(42)
        dimension = 384
        n_vectors = 10000
        
        vectors = np.random.randn(n_vectors, dimension).astype(np.float32)
        
        # Test Flat index
        print("\nTesting Flat index...")
        flat_index = FAISSIndex(dimension, index_type="flat", metric="cosine")
        flat_index.add(vectors)
        
        query = np.random.randn(1, dimension).astype(np.float32)
        distances, indices = flat_index.search(query, k=5)
        
        print(f"Top 5 results: {indices[0]}")
        print(f"Similarities: {distances[0]}")
        
        # Test IVF index
        print("\nTesting IVF index...")
        ivf_index = FAISSIndex(dimension, index_type="ivf", nlist=100, metric="cosine")
        ivf_index.train_and_add(vectors)
        
        distances, indices = ivf_index.search(query, k=5)
        print(f"Top 5 results: {indices[0]}")
        print(f"Similarities: {distances[0]}")
        
        # Test save/load
        print("\nTesting save/load...")
        ivf_index.save("/tmp/test_index.faiss")
        
        loaded_index = FAISSIndex(dimension)
        loaded_index.load("/tmp/test_index.faiss")
        
        distances2, indices2 = loaded_index.search(query, k=5)
        print(f"Loaded index results match: {np.allclose(indices, indices2)}")
