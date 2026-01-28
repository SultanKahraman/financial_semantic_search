#!/usr/bin/env python3
"""
Live News Semantic Search

Uses Finnhub API to fetch recent financial news and searches through it
using the fine-tuned embedding model.

This demonstrates the model's ability to generalize to real-world,
unseen data after being validated on historical data.

Usage:
    python search/live_news_search.py
    python search/live_news_search.py --ticker TSLA --query "stock price movement"
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
import argparse
import requests

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.sbert_encoder import FineTunedSBERTEncoder, SBERTEncoder
from search.vector_index import FAISSIndex
import numpy as np

# Finnhub API configuration
# Get your free API key at: https://finnhub.io/register
FINNHUB_API_KEY = "YOUR_API_KEY_HERE"  # Replace with your key
FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
FINNHUB_GENERAL_URL = "https://finnhub.io/api/v1/news"


def fetch_company_news(ticker: str, api_key: str, days_back: int = 7) -> list:
    """Fetch recent news for a specific company from Finnhub"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    params = {
        "symbol": ticker.upper(),
        "from": start_date.strftime("%Y-%m-%d"),
        "to": end_date.strftime("%Y-%m-%d"),
        "token": api_key
    }
    
    try:
        response = requests.get(FINNHUB_NEWS_URL, params=params)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        print(f"Error fetching news: {e}")
        return []


def fetch_general_news(api_key: str, category: str = "general") -> list:
    """Fetch general market news from Finnhub"""
    params = {
        "category": category,
        "token": api_key
    }
    
    try:
        response = requests.get(FINNHUB_GENERAL_URL, params=params)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        print(f"Error fetching news: {e}")
        return []


def search_news(query: str, headlines: list, encoder, k: int = 5) -> list:
    """Search through headlines using semantic similarity"""
    if not headlines:
        return []
    
    # Extract headline texts
    texts = [h.get("headline", "") for h in headlines]
    texts = [t for t in texts if t]  # Filter empty
    
    if not texts:
        return []
    
    # Encode all headlines
    headline_embeddings = encoder.encode(texts, normalize=True)
    
    # Encode query
    query_embedding = encoder.encode([query], normalize=True)
    
    # Build temporary FAISS index
    index = FAISSIndex(dimension=headline_embeddings.shape[1], index_type="flat", metric="cosine")
    index.add(headline_embeddings)
    
    # Search
    scores, indices = index.search(query_embedding, min(k, len(texts)))
    
    # Build results
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            article = headlines[idx]
            results.append({
                "headline": article.get("headline", ""),
                "source": article.get("source", "Unknown"),
                "url": article.get("url", ""),
                "date": datetime.fromtimestamp(article.get("datetime", 0)).strftime("%Y-%m-%d %H:%M") if article.get("datetime") else "Unknown",
                "score": float(score)
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Live News Semantic Search")
    parser.add_argument("--api_key", type=str, default=FINNHUB_API_KEY,
                       help="Finnhub API key")
    parser.add_argument("--ticker", type=str, default=None,
                       help="Stock ticker for company-specific news (e.g., AAPL, TSLA)")
    parser.add_argument("--query", type=str, default=None,
                       help="Search query (if not provided, runs interactive mode)")
    parser.add_argument("--days", type=int, default=7,
                       help="Days of news to fetch for company news")
    parser.add_argument("--model_path", type=str, 
                       default="saved_models/sbert/seed_42/best_model",
                       help="Path to fine-tuned model")
    parser.add_argument("--top_k", type=int, default=5,
                       help="Number of results to show")
    args = parser.parse_args()
    
    # Validate API key
    if args.api_key == "YOUR_API_KEY_HERE":
        print("="*60)
        print("ERROR: Please provide your Finnhub API key!")
        print("="*60)
        print("\n1. Get a free API key at: https://finnhub.io/register")
        print("2. Run with: python search/live_news_search.py --api_key YOUR_KEY")
        print("\nOr edit line 28 of this file to add your key directly.")
        return
    
    print("\n" + "="*60)
    print("Live News Semantic Search")
    print("="*60)
    
    # Load encoder
    print("\nLoading fine-tuned model...")
    try:
        encoder = FineTunedSBERTEncoder(checkpoint_path=args.model_path)
        encoder.load()
        print("✓ Loaded fine-tuned SBERT")
    except Exception as e:
        print(f"Could not load fine-tuned model: {e}")
        print("Falling back to base SBERT...")
        encoder = SBERTEncoder()
        encoder.load()
    
    # Fetch news
    print("\nFetching live news from Finnhub...")
    if args.ticker:
        headlines = fetch_company_news(args.ticker, args.api_key, args.days)
        print(f"✓ Fetched {len(headlines)} articles for {args.ticker.upper()}")
    else:
        headlines = fetch_general_news(args.api_key)
        print(f"✓ Fetched {len(headlines)} general market articles")
    
    if not headlines:
        print("No news articles found. Check your API key or try a different ticker.")
        return
    
    # Interactive or single query mode
    if args.query:
        # Single query mode
        results = search_news(args.query, headlines, encoder, args.top_k)
        print(f"\nQuery: '{args.query}'")
        print("-"*60)
        for r in results:
            print(f"\n[{r['score']:.4f}] {r['headline']}")
            print(f"   Source: {r['source']} | Date: {r['date']}")
            if r['url']:
                print(f"   URL: {r['url']}")
    else:
        # Interactive mode
        print("\n" + "-"*60)
        print("Ready! Type a query to search live news.")
        print("Type 'refresh' to fetch new articles.")
        print("Type 'quit' to exit.")
        print("-"*60)
        
        while True:
            try:
                query = input("\nQuery> ").strip()
            except EOFError:
                break
            
            if query.lower() in ['quit', 'exit']:
                break
            
            if query.lower() == 'refresh':
                print("Refreshing news...")
                if args.ticker:
                    headlines = fetch_company_news(args.ticker, args.api_key, args.days)
                else:
                    headlines = fetch_general_news(args.api_key)
                print(f"✓ Fetched {len(headlines)} articles")
                continue
            
            if not query:
                continue
            
            results = search_news(query, headlines, encoder, args.top_k)
            
            print(f"\nTop {len(results)} results:")
            for r in results:
                print(f"\n  [{r['score']:.4f}] {r['headline']}")
                print(f"     Source: {r['source']} | Date: {r['date']}")


if __name__ == "__main__":
    main()
