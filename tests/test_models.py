"""
Tests for Model Encoders

Tests for SBERT and FinBERT encoder wrappers.
"""

import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestBaseEncoder:
    """Tests for BaseEncoder interface"""
    
    def test_similarity_computation(self):
        """Similarity computation with normalized vectors"""
        from models.base_encoder import BaseEncoder
        import numpy as np
        
        # Create mock encoder (just for testing similarity)
        class MockEncoder(BaseEncoder):
            def load(self): return self
            def encode(self, texts, **kwargs): pass
            def encode_queries(self, queries, **kwargs): pass
            def save(self, path): pass
            def load_from_path(self, path): return self
        
        encoder = MockEncoder("test", "cpu")
        
        # Test with orthogonal vectors
        v1 = np.array([[1, 0, 0], [0, 1, 0]])
        v2 = np.array([[1, 0, 0], [0, 0, 1]])
        
        sim = encoder.similarity(v1, v2)
        
        assert sim.shape == (2, 2)
        assert sim[0, 0] == pytest.approx(1.0)  # Same vector
        assert sim[1, 1] == pytest.approx(0.0)  # Orthogonal
    
    def test_most_similar(self):
        """Most similar returns correct indices"""
        from models.base_encoder import BaseEncoder
        import numpy as np
        
        class MockEncoder(BaseEncoder):
            def load(self): return self
            def encode(self, texts, **kwargs): pass
            def encode_queries(self, queries, **kwargs): pass
            def save(self, path): pass
            def load_from_path(self, path): return self
        
        encoder = MockEncoder("test", "cpu")
        
        query = np.array([1, 0, 0])
        corpus = np.array([
            [1, 0, 0],    # Most similar (same)
            [0.9, 0.1, 0],  # Second most similar
            [0, 1, 0],    # Orthogonal
            [0, 0, 1],    # Orthogonal
        ])
        
        results = encoder.most_similar(query, corpus, top_k=2)
        
        assert len(results) == 2
        assert results[0][0] == 0  # Index of most similar
        assert results[0][1] == pytest.approx(1.0)  # Perfect similarity


# Integration tests (require model downloads)
@pytest.mark.slow
class TestSBERTEncoder:
    """Integration tests for SBERT encoder"""
    
    def test_load_and_encode(self):
        """Can load model and encode texts"""
        from models.sbert_encoder import SBERTEncoder
        
        encoder = SBERTEncoder()
        encoder.load()
        
        texts = ["Hello world", "Financial news"]
        embeddings = encoder.encode(texts, show_progress=False)
        
        assert embeddings.shape == (2, 384)
        assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)
    
    def test_embedding_dimension(self):
        """Check embedding dimension"""
        from models.sbert_encoder import SBERTEncoder
        
        encoder = SBERTEncoder()
        encoder.load()
        
        assert encoder.embedding_dim == 384


@pytest.mark.slow
class TestFinBERTEncoder:
    """Integration tests for FinBERT encoder"""
    
    def test_load_and_encode(self):
        """Can load model and encode texts"""
        from models.finbert_encoder import FinBERTEncoder
        
        encoder = FinBERTEncoder()
        encoder.load()
        
        texts = ["Stock market rises", "Earnings beat expectations"]
        embeddings = encoder.encode(texts, show_progress=False)
        
        assert embeddings.shape == (2, 768)
    
    def test_mean_pooling(self):
        """Mean pooling produces reasonable embeddings"""
        from models.finbert_encoder import FinBERTEncoder
        
        encoder = FinBERTEncoder(pooling_strategy="mean")
        encoder.load()
        
        text = "Apple reports record earnings"
        emb = encoder.encode(text, show_progress=False)
        
        # Check it's normalized
        assert np.allclose(np.linalg.norm(emb), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
