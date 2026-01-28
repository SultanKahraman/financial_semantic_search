# Triplet Generator for Contrastive Learning
# Generates (anchor, positive, negative) triplets from topic labels

import sys
from pathlib import Path
from typing import List, Tuple, Optional, Iterator
from dataclasses import dataclass
import random

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config


@dataclass
class Triplet:
    """A single triplet for contrastive learning"""
    anchor: str      # Query text
    positive: str    # Same topic as anchor
    negative: str    # Different topic from anchor
    anchor_label: int
    positive_label: int
    negative_label: int


class TripletGenerator:
    """
    Generate triplets from labeled data for triplet loss training.
    
    For each anchor:
    - Positive: randomly sampled text from the SAME topic
    - Negative: randomly sampled text from a DIFFERENT topic
    """
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        seed: int = 42
    ):
        """
        Args:
            texts: List of text samples
            labels: List of topic labels (integers)
            seed: Random seed for reproducibility
        """
        self.texts = texts
        self.labels = labels
        self.seed = seed
        self.rng = random.Random(seed)
        
        # Build index: topic -> list of indices
        self.topic_to_indices: dict = {}
        for idx, label in enumerate(labels):
            if label not in self.topic_to_indices:
                self.topic_to_indices[label] = []
            self.topic_to_indices[label].append(idx)
        
        self.all_topics = list(self.topic_to_indices.keys())
    
    def generate_triplet(self, anchor_idx: int) -> Triplet:
        """
        Generate a single triplet for the given anchor.
        
        Args:
            anchor_idx: Index of the anchor text
        
        Returns:
            Triplet with anchor, positive, and negative
        """
        anchor_text = self.texts[anchor_idx]
        anchor_label = self.labels[anchor_idx]
        
        # Get positive: same topic, different sample
        same_topic_indices = [
            i for i in self.topic_to_indices[anchor_label] 
            if i != anchor_idx
        ]
        
        if not same_topic_indices:
            # If no other samples in same topic, use the anchor itself
            positive_idx = anchor_idx
        else:
            positive_idx = self.rng.choice(same_topic_indices)
        
        positive_text = self.texts[positive_idx]
        positive_label = self.labels[positive_idx]
        
        # Get negative: different topic
        different_topics = [t for t in self.all_topics if t != anchor_label]
        negative_topic = self.rng.choice(different_topics)
        negative_idx = self.rng.choice(self.topic_to_indices[negative_topic])
        negative_text = self.texts[negative_idx]
        negative_label = self.labels[negative_idx]
        
        return Triplet(
            anchor=anchor_text,
            positive=positive_text,
            negative=negative_text,
            anchor_label=anchor_label,
            positive_label=positive_label,
            negative_label=negative_label
        )
    
    def generate_triplets(
        self,
        n_triplets: Optional[int] = None,
        triplets_per_anchor: int = 1
    ) -> List[Triplet]:
        """
        Generate multiple triplets.
        
        Args:
            n_triplets: Total number of triplets (if None, use all anchors)
            triplets_per_anchor: Number of triplets to generate per anchor
        
        Returns:
            List of Triplet objects
        """
        triplets = []
        
        if n_triplets is None:
            # Generate triplets_per_anchor triplets for each sample
            for anchor_idx in range(len(self.texts)):
                for _ in range(triplets_per_anchor):
                    triplets.append(self.generate_triplet(anchor_idx))
        else:
            # Generate exactly n_triplets
            anchor_indices = self.rng.choices(range(len(self.texts)), k=n_triplets)
            for anchor_idx in anchor_indices:
                triplets.append(self.generate_triplet(anchor_idx))
        
        return triplets
    
    def generate_hard_negatives(
        self,
        anchor_idx: int,
        embeddings: np.ndarray,
        n_candidates: int = 10
    ) -> Triplet:
        """
        Generate a triplet with hard negative mining.
        
        Hard negatives are samples from different topics that are 
        closest to the anchor in embedding space.
        
        Args:
            anchor_idx: Index of the anchor
            embeddings: Pre-computed embeddings for all samples
            n_candidates: Number of candidates to consider for hard negative
        
        Returns:
            Triplet with hard negative
        """
        anchor_label = self.labels[anchor_idx]
        anchor_emb = embeddings[anchor_idx]
        
        # Get indices of different-topic samples
        different_topic_indices = [
            i for i, label in enumerate(self.labels)
            if label != anchor_label
        ]
        
        # Compute similarities
        different_embs = embeddings[different_topic_indices]
        similarities = np.dot(different_embs, anchor_emb) / (
            np.linalg.norm(different_embs, axis=1) * np.linalg.norm(anchor_emb)
        )
        
        # Get top-n most similar (hardest negatives)
        top_indices = np.argsort(similarities)[-n_candidates:]
        
        # Randomly sample from hard negatives
        hard_neg_local_idx = self.rng.choice(top_indices)
        hard_neg_idx = different_topic_indices[hard_neg_local_idx]
        
        # Get positive
        same_topic_indices = [
            i for i in self.topic_to_indices[anchor_label]
            if i != anchor_idx
        ]
        positive_idx = self.rng.choice(same_topic_indices) if same_topic_indices else anchor_idx
        
        return Triplet(
            anchor=self.texts[anchor_idx],
            positive=self.texts[positive_idx],
            negative=self.texts[hard_neg_idx],
            anchor_label=anchor_label,
            positive_label=self.labels[positive_idx],
            negative_label=self.labels[hard_neg_idx]
        )


class TripletDataset(Dataset):
    """PyTorch Dataset for triplets"""
    
    def __init__(
        self,
        triplets: List[Triplet],
        return_labels: bool = False
    ):
        """
        Args:
            triplets: List of Triplet objects
            return_labels: If True, also return topic labels
        """
        self.triplets = triplets
        self.return_labels = return_labels
    
    def __len__(self) -> int:
        return len(self.triplets)
    
    def __getitem__(self, idx: int):
        triplet = self.triplets[idx]
        
        if self.return_labels:
            return {
                "anchor": triplet.anchor,
                "positive": triplet.positive,
                "negative": triplet.negative,
                "anchor_label": triplet.anchor_label,
                "positive_label": triplet.positive_label,
                "negative_label": triplet.negative_label,
            }
        else:
            return {
                "anchor": triplet.anchor,
                "positive": triplet.positive,
                "negative": triplet.negative,
            }


def create_triplet_dataloader(
    df: pd.DataFrame,
    batch_size: int = 32,
    n_triplets: Optional[int] = None,
    triplets_per_anchor: int = 1,
    seed: int = 42,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create a DataLoader of triplets from a DataFrame.
    
    Args:
        df: DataFrame with 'text' and 'label' columns
        batch_size: Batch size
        n_triplets: Total number of triplets (None = all)
        triplets_per_anchor: Triplets per anchor sample
        seed: Random seed
        shuffle: Whether to shuffle
        num_workers: Number of workers for data loading
    
    Returns:
        DataLoader yielding batches of triplets
    """
    generator = TripletGenerator(
        texts=df["text"].tolist(),
        labels=df["label"].tolist(),
        seed=seed
    )
    
    triplets = generator.generate_triplets(
        n_triplets=n_triplets,
        triplets_per_anchor=triplets_per_anchor
    )
    
    dataset = TripletDataset(triplets, return_labels=True)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=triplet_collate_fn
    )


def triplet_collate_fn(batch: List[dict]) -> dict:
    """Collate function for triplet batches"""
    return {
        "anchor": [item["anchor"] for item in batch],
        "positive": [item["positive"] for item in batch],
        "negative": [item["negative"] for item in batch],
        "anchor_label": [item["anchor_label"] for item in batch],
        "positive_label": [item["positive_label"] for item in batch],
        "negative_label": [item["negative_label"] for item in batch],
    }


if __name__ == "__main__":
    # Test the triplet generator
    from twitter_finance import load_twitter_finance_data
    
    print("Loading dataset...")
    dataset = load_twitter_finance_data()
    
    print("\nGenerating triplets...")
    generator = TripletGenerator(
        texts=dataset.train["text"].tolist(),
        labels=dataset.train["label"].tolist(),
        seed=42
    )
    
    triplets = generator.generate_triplets(n_triplets=5)
    
    print(f"\nGenerated {len(triplets)} triplets:")
    for i, t in enumerate(triplets):
        print(f"\n--- Triplet {i+1} ---")
        print(f"Anchor [{dataset.topic_labels[t.anchor_label]}]: {t.anchor[:60]}...")
        print(f"Positive [{dataset.topic_labels[t.positive_label]}]: {t.positive[:60]}...")
        print(f"Negative [{dataset.topic_labels[t.negative_label]}]: {t.negative[:60]}...")
    
    print("\nCreating DataLoader...")
    dataloader = create_triplet_dataloader(dataset.train, batch_size=4, n_triplets=100)
    
    batch = next(iter(dataloader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Batch size: {len(batch['anchor'])}")
