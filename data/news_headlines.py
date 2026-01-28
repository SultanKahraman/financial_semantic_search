# News Headlines Loader
# Flexible loader for historical news headlines (57M+ records)

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any, Iterator, Union
from dataclasses import dataclass
from datetime import datetime, date
import json
import os

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config


# HuggingFace dataset for financial news
HF_DATASET_NAME = "Brianferrell787/financial-news-multisource"
# Set your HF token via: export HF_TOKEN=your_token_here (or use huggingface-cli login)
HF_TOKEN = os.environ.get("HF_TOKEN", None)


@dataclass
class NewsHeadline:
    """A single news headline record"""
    headline: str
    date: Optional[datetime] = None
    ticker: Optional[str] = None
    source: Optional[str] = None
    url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


def load_hf_financial_news(
    n_samples: Optional[int] = None,
    streaming: bool = True
) -> pd.DataFrame:
    """
    Load financial news from HuggingFace dataset.
    
    Args:
        n_samples: Number of samples to load (None = all, may be large!)
        streaming: Use streaming mode for large datasets
    
    Returns:
        DataFrame with headline, date, source columns
    """
    from datasets import load_dataset
    
    if streaming:
        ds = load_dataset(
            HF_DATASET_NAME, 
            split="train", 
            streaming=True,
            token=HF_TOKEN
        )
        
        records = []
        for i, item in enumerate(ds):
            if n_samples and i >= n_samples:
                break
            
            # Parse extra_fields JSON
            extra = {}
            if item.get("extra_fields"):
                try:
                    extra = json.loads(item["extra_fields"])
                except:
                    pass
            
            records.append({
                "headline": item["text"][:500] if item.get("text") else "",  # Truncate long articles
                "date": item.get("date"),
                "source": extra.get("publication", extra.get("source", "")),
                "url": extra.get("url", ""),
            })
        
        return pd.DataFrame(records)
    else:
        ds = load_dataset(HF_DATASET_NAME, split="train", token=HF_TOKEN)
        if n_samples:
            ds = ds.select(range(min(n_samples, len(ds))))
        return ds.to_pandas()


class NewsHeadlinesLoader:
    """
    Loader for large historical news headlines dataset.
    
    Supports multiple formats (CSV, JSON, Parquet) and streaming
    for memory-efficient processing of 57M+ records.
    """
    
    # Common column name variations
    HEADLINE_COLUMNS = ["headline", "title", "text", "content", "news"]
    DATE_COLUMNS = ["date", "datetime", "timestamp", "published", "pub_date"]
    TICKER_COLUMNS = ["ticker", "symbol", "stock", "company"]
    SOURCE_COLUMNS = ["source", "publisher", "outlet", "provider"]
    
    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        headline_col: Optional[str] = None,
        date_col: Optional[str] = None,
        ticker_col: Optional[str] = None,
        source_col: Optional[str] = None,
        date_format: Optional[str] = None
    ):
        """
        Args:
            file_path: Path to headlines file (CSV, JSON, or Parquet)
            headline_col: Name of the headline column (auto-detected if None)
            date_col: Name of the date column (auto-detected if None)
            ticker_col: Name of the ticker column (optional)
            source_col: Name of the source column (optional)
            date_format: Date format string for parsing
        """
        config = get_config()
        self.file_path = Path(file_path) if file_path else config.paths.headlines_path
        
        self.headline_col = headline_col
        self.date_col = date_col
        self.ticker_col = ticker_col
        self.source_col = source_col
        self.date_format = date_format
        
        self._df: Optional[pd.DataFrame] = None
        self._column_mapping: Dict[str, str] = {}
    
    def _detect_file_format(self) -> str:
        """Detect file format from extension"""
        if self.file_path is None:
            raise ValueError("No file path specified. Use set_headlines_path() or provide file_path.")
        
        suffix = self.file_path.suffix.lower()
        if suffix == ".csv":
            return "csv"
        elif suffix == ".json" or suffix == ".jsonl":
            return "json"
        elif suffix == ".parquet" or suffix == ".pq":
            return "parquet"
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    
    def _auto_detect_columns(self, df: pd.DataFrame) -> None:
        """Auto-detect column names from common patterns"""
        columns = [c.lower() for c in df.columns]
        col_mapping = {c.lower(): c for c in df.columns}
        
        # Detect headline column
        if self.headline_col is None:
            for candidate in self.HEADLINE_COLUMNS:
                if candidate in columns:
                    self.headline_col = col_mapping[candidate]
                    break
            if self.headline_col is None:
                raise ValueError(f"Could not detect headline column. Available: {df.columns.tolist()}")
        
        # Detect date column
        if self.date_col is None:
            for candidate in self.DATE_COLUMNS:
                if candidate in columns:
                    self.date_col = col_mapping[candidate]
                    break
        
        # Detect optional columns
        if self.ticker_col is None:
            for candidate in self.TICKER_COLUMNS:
                if candidate in columns:
                    self.ticker_col = col_mapping[candidate]
                    break
        
        if self.source_col is None:
            for candidate in self.SOURCE_COLUMNS:
                if candidate in columns:
                    self.source_col = col_mapping[candidate]
                    break
    
    def load(
        self,
        n_rows: Optional[int] = None,
        sample_frac: Optional[float] = None,
        seed: int = 42
    ) -> pd.DataFrame:
        """
        Load headlines into memory.
        
        Args:
            n_rows: Maximum number of rows to load
            sample_frac: Fraction of data to sample (0.0 to 1.0)
            seed: Random seed for sampling
        
        Returns:
            DataFrame with headlines
        """
        if self.file_path is None:
            raise ValueError("No file path specified")
        
        file_format = self._detect_file_format()
        
        # Load based on format
        if file_format == "csv":
            self._df = pd.read_csv(self.file_path, nrows=n_rows)
        elif file_format == "json":
            if self.file_path.suffix == ".jsonl":
                self._df = pd.read_json(self.file_path, lines=True, nrows=n_rows)
            else:
                self._df = pd.read_json(self.file_path)
                if n_rows:
                    self._df = self._df.head(n_rows)
        elif file_format == "parquet":
            self._df = pd.read_parquet(self.file_path)
            if n_rows:
                self._df = self._df.head(n_rows)
        
        # Sample if requested
        if sample_frac is not None and sample_frac < 1.0:
            self._df = self._df.sample(frac=sample_frac, random_state=seed)
        
        # Auto-detect columns
        self._auto_detect_columns(self._df)
        
        # Parse dates if column exists
        if self.date_col and self.date_col in self._df.columns:
            try:
                self._df[self.date_col] = pd.to_datetime(
                    self._df[self.date_col],
                    format=self.date_format,
                    errors="coerce"
                )
            except Exception:
                pass  # Keep as-is if parsing fails
        
        return self._df
    
    def stream(
        self,
        chunk_size: int = 10000
    ) -> Iterator[pd.DataFrame]:
        """
        Stream headlines in chunks for memory-efficient processing.
        
        Args:
            chunk_size: Number of records per chunk
        
        Yields:
            DataFrame chunks
        """
        if self.file_path is None:
            raise ValueError("No file path specified")
        
        file_format = self._detect_file_format()
        
        if file_format == "csv":
            for chunk in pd.read_csv(self.file_path, chunksize=chunk_size):
                if not self._column_mapping:
                    self._auto_detect_columns(chunk)
                yield chunk
        
        elif file_format == "json":
            if self.file_path.suffix == ".jsonl":
                for chunk in pd.read_json(
                    self.file_path, 
                    lines=True, 
                    chunksize=chunk_size
                ):
                    if not self._column_mapping:
                        self._auto_detect_columns(chunk)
                    yield chunk
            else:
                # For regular JSON, load all and chunk manually
                df = pd.read_json(self.file_path)
                self._auto_detect_columns(df)
                for i in range(0, len(df), chunk_size):
                    yield df.iloc[i:i+chunk_size]
        
        elif file_format == "parquet":
            # Parquet doesn't support native streaming, load and chunk
            df = pd.read_parquet(self.file_path)
            self._auto_detect_columns(df)
            for i in range(0, len(df), chunk_size):
                yield df.iloc[i:i+chunk_size]
    
    def get_headlines(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        ticker: Optional[str] = None,
        source: Optional[str] = None,
        max_results: Optional[int] = None
    ) -> List[NewsHeadline]:
        """
        Get headlines with optional filtering.
        
        Args:
            start_date: Filter headlines on or after this date
            end_date: Filter headlines on or before this date
            ticker: Filter by stock ticker
            source: Filter by news source
            max_results: Maximum number of results
        
        Returns:
            List of NewsHeadline objects
        """
        if self._df is None:
            self.load()
        
        df = self._df.copy()
        
        # Apply filters
        if start_date and self.date_col:
            start = pd.to_datetime(start_date)
            df = df[df[self.date_col] >= start]
        
        if end_date and self.date_col:
            end = pd.to_datetime(end_date)
            df = df[df[self.date_col] <= end]
        
        if ticker and self.ticker_col:
            df = df[df[self.ticker_col].str.upper() == ticker.upper()]
        
        if source and self.source_col:
            df = df[df[self.source_col].str.lower() == source.lower()]
        
        if max_results:
            df = df.head(max_results)
        
        # Convert to NewsHeadline objects
        headlines = []
        for _, row in df.iterrows():
            headlines.append(NewsHeadline(
                headline=row[self.headline_col],
                date=row.get(self.date_col) if self.date_col else None,
                ticker=row.get(self.ticker_col) if self.ticker_col else None,
                source=row.get(self.source_col) if self.source_col else None,
            ))
        
        return headlines
    
    def get_headline_texts(self) -> List[str]:
        """Get just the headline texts as a list"""
        if self._df is None:
            self.load()
        return self._df[self.headline_col].tolist()
    
    @property
    def is_loaded(self) -> bool:
        return self._df is not None
    
    @property
    def num_headlines(self) -> int:
        return len(self._df) if self._df is not None else 0


def create_sample_headlines_file(
    output_path: Path,
    n_samples: int = 1000
) -> Path:
    """
    Create a sample headlines file for testing.
    
    Generates random financial headlines for development/testing.
    """
    import random
    
    tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NVDA", "JPM", "BAC", "WFC"]
    sources = ["Reuters", "Bloomberg", "CNBC", "WSJ", "MarketWatch", "Yahoo Finance"]
    
    templates = [
        "{ticker} shares rise {pct}% on strong earnings",
        "{ticker} announces quarterly dividend of ${amt}",
        "{ticker} CEO comments on market conditions",
        "Analyst upgrades {ticker} to Buy with ${target} target",
        "{ticker} reports {pct}% revenue growth in Q{q}",
        "Fed signals potential rate {direction} in coming months",
        "{ticker} acquires startup for ${amt}M in all-cash deal",
        "{ticker} faces regulatory scrutiny over {issue}",
        "Breaking: {ticker} {direction}s {pct}% in pre-market trading",
        "{ticker} launches new product line, stock reacts positively",
    ]
    
    records = []
    base_date = datetime(2020, 1, 1)
    
    for i in range(n_samples):
        template = random.choice(templates)
        ticker = random.choice(tickers)
        
        headline = template.format(
            ticker=ticker,
            pct=random.randint(1, 20),
            amt=random.randint(1, 100),
            target=random.randint(100, 500),
            q=random.randint(1, 4),
            direction=random.choice(["rise", "fall", "jump", "drop"]),
            issue=random.choice(["privacy", "antitrust", "data handling"])
        )
        
        records.append({
            "headline": headline,
            "date": (base_date + pd.Timedelta(days=random.randint(0, 1500))).isoformat(),
            "ticker": ticker,
            "source": random.choice(sources)
        })
    
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    
    return output_path


if __name__ == "__main__":
    # Create sample file for testing
    sample_path = Path(__file__).parent.parent / "data_cache" / "sample_headlines.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("Creating sample headlines file...")
    create_sample_headlines_file(sample_path, n_samples=1000)
    print(f"Created: {sample_path}")
    
    # Test loader
    print("\nLoading sample headlines...")
    loader = NewsHeadlinesLoader(sample_path)
    df = loader.load()
    
    print(f"Loaded {loader.num_headlines} headlines")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nSample headlines:")
    for h in loader.get_headlines(max_results=3):
        print(f"  [{h.ticker}] {h.headline}")
