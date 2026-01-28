# Twitter Financial News Dataset Loader
# Loads the zeroshot/twitter-financial-news-topic dataset from HuggingFace

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from datasets import load_dataset, Dataset, DatasetDict
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config


@dataclass
class TwitterFinanceDataset:
    """Container for Twitter Financial News data splits"""
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    topic_labels: Dict[int, str]
    
    @property
    def num_topics(self) -> int:
        return len(self.topic_labels)
    
    @property
    def total_samples(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)
    
    def get_topic_distribution(self, split: str = "train") -> Dict[str, int]:
        """Get distribution of topics in a split"""
        df = getattr(self, split)
        counts = df["label"].value_counts().to_dict()
        return {self.topic_labels[k]: v for k, v in counts.items()}


def load_twitter_finance_data(
    test_size: float = 0.1,
    cache_dir: Optional[Path] = None,
    force_reload: bool = False
) -> TwitterFinanceDataset:
    """
    Load Twitter Financial News Topic dataset from HuggingFace.
    
    The dataset contains ~21,000 financial tweets with 20 topic labels:
    - Analyst Update, Fed/Central Banks, Earnings, M&A, Crypto, etc.
    
    Args:
        test_size: Fraction of validation set to use as test set
        cache_dir: Directory to cache the dataset
        force_reload: If True, re-download the dataset
    
    Returns:
        TwitterFinanceDataset with train, validation, and test splits
    """
    config = get_config()
    cache_dir = cache_dir or config.paths.data_dir
    
    # Load from HuggingFace
    dataset = load_dataset(
        config.dataset_name,
        cache_dir=str(cache_dir),
        download_mode="force_redownload" if force_reload else "reuse_dataset_if_exists"
    )
    
    # Convert to DataFrames
    train_df = dataset["train"].to_pandas()
    valid_df = dataset["validation"].to_pandas()
    
    # Rename columns for consistency
    train_df = train_df.rename(columns={"text": "text", "label": "label"})
    valid_df = valid_df.rename(columns={"text": "text", "label": "label"})
    
    # Split validation into validation and test
    # Stratified split to maintain topic distribution
    from sklearn.model_selection import train_test_split
    
    valid_df, test_df = train_test_split(
        valid_df,
        test_size=test_size,
        stratify=valid_df["label"],
        random_state=42
    )
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    # Add topic name column
    for df in [train_df, valid_df, test_df]:
        df["topic_name"] = df["label"].map(config.topic_labels)
    
    return TwitterFinanceDataset(
        train=train_df,
        validation=valid_df,
        test=test_df,
        topic_labels=config.topic_labels
    )


def get_samples_by_topic(
    dataset: TwitterFinanceDataset,
    topic_id: int,
    split: str = "train",
    n_samples: Optional[int] = None
) -> List[str]:
    """
    Get text samples for a specific topic.
    
    Args:
        dataset: TwitterFinanceDataset instance
        topic_id: Topic label (0-19)
        split: Which split to use ("train", "validation", "test")
        n_samples: Number of samples to return (None = all)
    
    Returns:
        List of text samples
    """
    df = getattr(dataset, split)
    samples = df[df["label"] == topic_id]["text"].tolist()
    
    if n_samples is not None:
        samples = samples[:n_samples]
    
    return samples


def get_topic_pairs(
    dataset: TwitterFinanceDataset,
    split: str = "train"
) -> List[Tuple[int, int]]:
    """
    Get all unique pairs of different topics.
    
    Useful for generating negative pairs in triplet loss.
    
    Returns:
        List of (topic_a, topic_b) tuples where topic_a != topic_b
    """
    topics = list(dataset.topic_labels.keys())
    pairs = []
    
    for i, t1 in enumerate(topics):
        for t2 in topics[i+1:]:
            pairs.append((t1, t2))
    
    return pairs


if __name__ == "__main__":
    # Test the loader
    print("Loading Twitter Financial News dataset...")
    dataset = load_twitter_finance_data()
    
    print(f"\nDataset loaded successfully!")
    print(f"Total samples: {dataset.total_samples}")
    print(f"Train: {len(dataset.train)}")
    print(f"Validation: {len(dataset.validation)}")
    print(f"Test: {len(dataset.test)}")
    print(f"Number of topics: {dataset.num_topics}")
    
    print("\nTopic distribution (train):")
    for topic, count in sorted(dataset.get_topic_distribution().items(), key=lambda x: -x[1]):
        print(f"  {topic}: {count}")
    
    print("\nSample texts:")
    for i in range(3):
        row = dataset.train.iloc[i]
        print(f"  [{row['topic_name']}] {row['text'][:100]}...")
