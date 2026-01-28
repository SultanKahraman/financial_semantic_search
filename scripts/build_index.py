#!/usr/bin/env python3
"""
Build Search Index

Builds a FAISS index from historical news headlines dataset.

Usage:
    python scripts/build_index.py --headlines_path data/headlines.csv
    python scripts/build_index.py --model sbert --output indices/sbert_index
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import get_config, set_headlines_path
from data.news_headlines import NewsHeadlinesLoader, create_sample_headlines_file
from models.sbert_encoder import SBERTEncoder, FineTunedSBERTEncoder
from models.finbert_encoder import FinBERTEncoder, FineTunedFinBERTEncoder
from search.search_engine import SemanticSearchEngine


def parse_args():
    parser = argparse.ArgumentParser(description="Build search index")
    
    parser.add_argument("--headlines_path", type=str, default=None,
                       help="Path to headlines file (CSV, JSON, or Parquet)")
    parser.add_argument("--model", type=str, default="sbert",
                       choices=["sbert", "sbert-ft", "finbert", "finbert-ft"],
                       help="Model to use for encoding")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to fine-tuned model (for sbert-ft/finbert-ft)")
    parser.add_argument("--output", type=str, default="indices/default",
                       help="Output directory for index")
    parser.add_argument("--index_type", type=str, default="ivf",
                       choices=["flat", "ivf"],
                       help="FAISS index type")
    parser.add_argument("--sample_size", type=int, default=None,
                       help="Sample size (for testing with large datasets)")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size for encoding")
    parser.add_argument("--create_sample", action="store_true",
                       help="Create sample headlines file for testing")
    parser.add_argument("--use_hf", action="store_true",
                       help="Use HuggingFace dataset (Brianferrell787/financial-news-multisource)")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA")
    
    return parser.parse_args()


def load_encoder(args, device):
    """Load the specified encoder"""
    if args.model == "sbert":
        print("Loading Base Sentence-BERT...")
        encoder = SBERTEncoder(device=device)
        encoder.load()
    
    elif args.model == "sbert-ft":
        if args.model_path is None:
            args.model_path = "saved_models/sbert/seed_42/best_model"
        print(f"Loading Fine-Tuned Sentence-BERT from {args.model_path}...")
        encoder = FineTunedSBERTEncoder(checkpoint_path=args.model_path, device=device)
        encoder.load()
    
    elif args.model == "finbert":
        print("Loading Base FinBERT...")
        encoder = FinBERTEncoder(device=device)
        encoder.load()
    
    elif args.model == "finbert-ft":
        if args.model_path is None:
            args.model_path = "saved_models/finbert/seed_42/best_model"
        print(f"Loading Fine-Tuned FinBERT from {args.model_path}...")
        encoder = FineTunedFinBERTEncoder(checkpoint_path=args.model_path, device=device)
        encoder.load()
    
    return encoder


def main():
    args = parse_args()
    
    print("="*60)
    print("Build Search Index")
    print("="*60)
    
    config = get_config()
    device = "cpu" if args.no_cuda else config.training.device
    print(f"\nDevice: {device}")
    
    # Create sample file if requested
    if args.create_sample:
        sample_path = Path("data_cache/sample_headlines.csv")
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\nCreating sample headlines file: {sample_path}")
        create_sample_headlines_file(sample_path, n_samples=5000)
        args.headlines_path = str(sample_path)
    
    # Check headlines path
    if args.headlines_path is None:
        print("\nNo headlines path specified. Use --headlines_path or --create_sample")
        print("Creating sample headlines for demo...")
        sample_path = Path("data_cache/sample_headlines.csv")
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        create_sample_headlines_file(sample_path, n_samples=5000)
        args.headlines_path = str(sample_path)
    
    # Load encoder
    encoder = load_encoder(args, device)
    
    # Load headlines
    if args.use_hf:
        from data.news_headlines import load_hf_financial_news
        print(f"\nLoading headlines from HuggingFace dataset...")
        df = load_hf_financial_news(n_samples=args.sample_size)
    else:
        print(f"\nLoading headlines from: {args.headlines_path}")
        loader = NewsHeadlinesLoader(args.headlines_path)
        
        if args.sample_size:
            df = loader.load(sample_frac=args.sample_size / 100000)  # Approximate
            df = df.head(args.sample_size)
        else:
            df = loader.load()
    
    print(f"Loaded {len(df)} headlines")
    
    # Get headline texts and metadata
    headlines = df["headline"].tolist()
    
    # Get dates if available
    dates = None
    if "date" in df.columns:
        dates = df["date"].tolist()
    
    # Get tickers if available
    tickers = None
    if "ticker" in df.columns:
        tickers = df["ticker"].tolist()
    
    # Get source if available 
    if "source" in df.columns:
        # We can store source in metadata
        metadata = [{"source": s} for s in df["source"].tolist()]
    else:
        metadata = None
    
    # Create search engine
    print("\nCreating search engine...")
    engine = SemanticSearchEngine(encoder)
    
    # Build index
    print(f"Building {args.index_type.upper()} index...")
    engine.build_index(
        headlines=headlines,
        dates=dates,
        tickers=tickers,
        batch_size=args.batch_size,
        index_type=args.index_type,
        show_progress=True
    )
    
    # Save index
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving index to: {output_dir}")
    engine.save(str(output_dir))
    
    # Test search
    print("\n" + "="*60)
    print("Testing Search")
    print("="*60)
    
    test_queries = [
        "Apple quarterly earnings",
        "Federal Reserve interest rate decision",
        "Tesla stock price movement",
        "Bitcoin cryptocurrency market"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = engine.search(query, k=3)
        for r in results:
            print(f"  {r.rank}. [{r.score:.4f}] {r.headline[:70]}...")
    
    print(f"\nIndex saved to: {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
