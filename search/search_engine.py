# Semantic Search Engine
# High-level search interface with date filtering

import sys
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
from dataclasses import dataclass
from datetime import datetime, date
import numpy as np
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config
from models.base_encoder import BaseEncoder
from search.vector_index import FAISSIndex


@dataclass
class SearchResult:
    """A single search result"""
    headline: str
    score: float
    rank: int
    date: Optional[datetime] = None
    ticker: Optional[str] = None
    source: Optional[str] = None
    metadata: Optional[Dict] = None


class SemanticSearchEngine:
    """
    Semantic search engine for financial news headlines.
    
    Combines an embedding model with a FAISS index for
    fast similarity search with optional filtering.
    """
    
    def __init__(
        self,
        encoder: BaseEncoder,
        index: Optional[FAISSIndex] = None
    ):
        """
        Args:
            encoder: Embedding model for encoding queries
            index: Pre-built FAISS index (optional)
        """
        self.encoder = encoder
        self.index = index
        
        # Document storage
        self.documents: List[Dict] = []
        self.document_dates: List[Optional[datetime]] = []
        self.document_tickers: List[Optional[str]] = []
    
    def build_index(
        self,
        headlines: List[str],
        dates: Optional[List[datetime]] = None,
        tickers: Optional[List[str]] = None,
        metadata: Optional[List[Dict]] = None,
        batch_size: int = 64,
        index_type: str = "ivf",
        show_progress: bool = True
    ) -> None:
        """
        Build the search index from headlines.
        
        Args:
            headlines: List of headline texts
            dates: Optional dates for each headline
            tickers: Optional tickers for each headline
            metadata: Optional metadata dicts for each headline
            batch_size: Batch size for encoding
            index_type: "flat" or "ivf"
            show_progress: Show progress bar
        """
        if show_progress:
            print(f"Encoding {len(headlines)} headlines...")
        
        # Encode all headlines
        embeddings = self.encoder.encode(
            headlines,
            batch_size=batch_size,
            show_progress=show_progress,
            normalize=True
        )
        
        # Create index
        dimension = embeddings.shape[1]
        config = get_config()
        
        self.index = FAISSIndex(
            dimension=dimension,
            index_type=index_type,
            nlist=config.search.nlist,
            nprobe=config.search.nprobe,
            metric="cosine"
        )
        
        if show_progress:
            print("Building FAISS index...")
        
        self.index.train_and_add(embeddings)
        
        # Store documents
        self.documents = [
            {
                "headline": h,
                "date": dates[i] if dates else None,
                "ticker": tickers[i] if tickers else None,
                "metadata": metadata[i] if metadata else None
            }
            for i, h in enumerate(headlines)
        ]
        
        self.document_dates = dates or [None] * len(headlines)
        self.document_tickers = tickers or [None] * len(headlines)
        
        if show_progress:
            print(f"Index built with {self.index.n_vectors} vectors")
    
    def search(
        self,
        query: str,
        k: int = 10,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        ticker: Optional[str] = None,
        rerank_k: Optional[int] = None
    ) -> List[SearchResult]:
        """
        Search for relevant headlines.
        
        Args:
            query: Search query text
            k: Number of results to return
            start_date: Filter headlines on or after this date
            end_date: Filter headlines on or before this date
            ticker: Filter by stock ticker
            rerank_k: If using filters, retrieve this many candidates for reranking
        
        Returns:
            List of SearchResult objects
        """
        if self.index is None or self.index.is_empty:
            raise ValueError("Index is empty. Build index first.")
        
        # Encode query
        query_embedding = self.encoder.encode_queries(query)
        
        # Determine how many to retrieve
        # If filtering, retrieve more candidates
        has_filters = start_date or end_date or ticker
        retrieve_k = rerank_k if (has_filters and rerank_k) else k * 10 if has_filters else k
        retrieve_k = min(retrieve_k, self.index.n_vectors)
        
        # Search
        scores, indices = self.index.search(query_embedding, retrieve_k)
        scores = scores[0]
        indices = indices[0]
        
        # Parse date filters
        if start_date:
            start_date = self._parse_date(start_date)
        if end_date:
            end_date = self._parse_date(end_date)
        
        # Filter and build results
        results = []
        for score, idx in zip(scores, indices):
            if idx < 0:  # FAISS returns -1 for invalid
                continue
            
            doc = self.documents[idx]
            
            # Apply filters
            if start_date and doc["date"]:
                if doc["date"] < start_date:
                    continue
            
            if end_date and doc["date"]:
                if doc["date"] > end_date:
                    continue
            
            if ticker and doc["ticker"]:
                if doc["ticker"].upper() != ticker.upper():
                    continue
            
            results.append(SearchResult(
                headline=doc["headline"],
                score=float(score),
                rank=len(results) + 1,
                date=doc["date"],
                ticker=doc["ticker"],
                metadata=doc["metadata"]
            ))
            
            if len(results) >= k:
                break
        
        return results
    
    def _parse_date(self, d: Union[str, date, datetime]) -> datetime:
        """Parse date to datetime"""
        if isinstance(d, datetime):
            return d
        elif isinstance(d, date):
            return datetime.combine(d, datetime.min.time())
        else:
            from dateutil.parser import parse
            return parse(d)
    
    def save(self, directory: str) -> None:
        """
        Save the search engine to disk.
        
        Args:
            directory: Directory to save to
        """
        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save index
        if self.index:
            self.index.save(str(save_dir / "index.faiss"))
        
        # Save documents
        with open(save_dir / "documents.pkl", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "dates": self.document_dates,
                "tickers": self.document_tickers
            }, f)
    
    def load(self, directory: str) -> "SemanticSearchEngine":
        """
        Load the search engine from disk.
        
        Args:
            directory: Directory to load from
        
        Returns:
            self
        """
        load_dir = Path(directory)
        
        # Load index
        index_path = load_dir / "index.faiss"
        if index_path.exists():
            self.index = FAISSIndex(self.encoder.embedding_dim)
            self.index.load(str(index_path))
        
        # Load documents
        docs_path = load_dir / "documents.pkl"
        if docs_path.exists():
            with open(docs_path, "rb") as f:
                data = pickle.load(f)
                self.documents = data["documents"]
                self.document_dates = data["dates"]
                self.document_tickers = data["tickers"]
        
        return self


def create_search_demo():
    """Create a simple command-line search demo"""
    import argparse
    from models.sbert_encoder import SBERTEncoder, FineTunedSBERTEncoder
    
    # Parse args
    parser = argparse.ArgumentParser(description="Run search demo")
    parser.add_argument("--index_dir", type=str, default="indices/final_sbert_ft_10k",
                       help="Directory containing the index")
    parser.add_argument("--model_path", type=str, default="saved_models/sbert/seed_42/best_model",
                       help="Path to fine-tuned model")
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("Semantic Search Engine")
    print("="*60)

    # 1. Load Encoder
    index_path = Path(args.index_dir)
    if index_path.exists():
        print(f"Loading Fine-Tuned SBERT from {args.model_path}...")
        try:
            encoder = FineTunedSBERTEncoder(checkpoint_path=args.model_path)
            encoder.load()
        except Exception:
            print("Could not load fine-tuned model, falling back to base SBERT...")
            encoder = SBERTEncoder()
            encoder.load()
    else:
        print("Index not found. Loading base SBERT for demo mode...")
        encoder = SBERTEncoder()
        encoder.load()

    # 2. Create Engine & Load Index
    engine = SemanticSearchEngine(encoder)
    
    if index_path.exists():
        print(f"Loading index from {args.index_dir}...")
        try:
            engine.load(args.index_dir)
            print(f"Loaded {len(engine.documents)} documents from index.")
        except Exception as e:
            print(f"Error loading index: {e}")
            print("Falling back to sample mode.")
            _build_sample_index(engine)
    else:
        _build_sample_index(engine)

    # 3. Interactive Loop
    print("\n" + "-"*60)
    print("Ready! Type a query to search (e.g., 'Tesla stock price').")
    print("Type 'quit' to exit.")
    print("-"*60)
    
    while True:
        try:
            query = input("\nQuery> ").strip()
        except EOFError:
            break
            
        if query.lower() in ['quit', 'exit']:
            break
        if not query:
            continue
        
        results = engine.search(query, k=5)
        
        print(f"\nTop {len(results)} results:")
        for r in results:
            print(f"  {r.rank}. [{r.score:.4f}] {r.headline}")
            if r.date:
                print(f"     Date: {r.date} | Ticker: {r.ticker}")


def _build_sample_index(engine):
    """Helper to build a small sample index for testing"""
    print("\nBuilding temporary index with sample headlines...")
    headlines = [
        "Apple reports record quarterly revenue of $123.9 billion",
        "Tesla stock plunges 12% after Elon Musk sells shares",
        "Federal Reserve raises interest rates by 0.75%",
        "Bitcoin crashes below $20,000 amid market panic",
        "Amazon announces 10,000 layoffs in cost-cutting move",
        "Microsoft acquires Activision Blizzard for $68.7 billion",
        "Oil prices surge above $100 per barrel on supply concerns",
        "Meta shares jump 20% on strong ad revenue growth",
        "Goldman Sachs reports Q3 earnings beat expectations",
        "Nvidia stock soars on AI chip demand surge",
    ]
    engine.build_index(headlines, show_progress=False)


if __name__ == "__main__":
    create_search_demo()
