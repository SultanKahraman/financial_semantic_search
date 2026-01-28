#!/usr/bin/env python3
"""
Train Sentence-BERT with Triplet Loss

Fine-tunes all-MiniLM-L6-v2 on the Twitter Financial News dataset
using triplet loss for topic-based semantic similarity.

Usage:
    python scripts/train_sbert.py --epochs 5 --batch_size 32
    python scripts/train_sbert.py --seeds 42 123 456 --quick
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from sentence_transformers import SentenceTransformer, losses
from torch.utils.data import DataLoader

from config.config import get_config, Config
from data.twitter_finance import load_twitter_finance_data
from data.triplet_generator import TripletGenerator, TripletDataset, triplet_collate_fn
from training.trainer import TripletTrainer, multi_seed_training
from training.callbacks import EarlyStopping, ModelCheckpoint, TensorBoardCallback


def parse_args():
    parser = argparse.ArgumentParser(description="Train Sentence-BERT with triplet loss")
    
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--margin", type=float, default=0.5, help="Triplet loss margin")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds")
    parser.add_argument("--save_dir", type=str, default="saved_models/sbert", help="Save directory")
    parser.add_argument("--subset", type=int, default=4000, help="Number of training samples to use")
    parser.add_argument("--quick", action="store_true", help="Quick test with tiny subset (500)")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA")
    
    return parser.parse_args()


def create_dataloaders(config, seed, subset_size=4000, quick=False):
    """Create train and validation dataloaders"""
    # Load dataset
    print("Loading Twitter Financial News dataset...")
    dataset = load_twitter_finance_data()
    
    # Subset for quick testing
    if quick:
        dataset.train = dataset.train.head(500)
        dataset.validation = dataset.validation.head(100)
    elif subset_size and subset_size < len(dataset.train):
        # Stratified sampling to maintain topic distribution
        dataset.train = dataset.train.groupby('label', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), subset_size // 20), random_state=seed)
        ).reset_index(drop=True)
        val_size = min(len(dataset.validation), subset_size // 4)
        dataset.validation = dataset.validation.head(val_size)
    
    print(f"Train samples: {len(dataset.train)}")
    print(f"Validation samples: {len(dataset.validation)}")
    
    # Create triplet generators
    train_generator = TripletGenerator(
        texts=dataset.train["text"].tolist(),
        labels=dataset.train["label"].tolist(),
        seed=seed
    )
    
    val_generator = TripletGenerator(
        texts=dataset.validation["text"].tolist(),
        labels=dataset.validation["label"].tolist(),
        seed=seed
    )
    
    # Generate triplets
    print("Generating triplets...")
    train_triplets = train_generator.generate_triplets(triplets_per_anchor=1)
    val_triplets = val_generator.generate_triplets(triplets_per_anchor=1)
    
    print(f"Train triplets: {len(train_triplets)}")
    print(f"Validation triplets: {len(val_triplets)}")
    
    # Create datasets
    train_dataset = TripletDataset(train_triplets, return_labels=True)
    val_dataset = TripletDataset(val_triplets, return_labels=True)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=triplet_collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.eval_batch_size,
        shuffle=False,
        collate_fn=triplet_collate_fn,
        num_workers=0
    )
    
    return train_loader, val_loader


def train_single_seed(args, seed):
    """Train with a single seed"""
    print(f"\n{'='*60}")
    print(f"Training with seed {seed}")
    print(f"{'='*60}\n")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Get config
    config = get_config()
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.margin = args.margin
    
    if args.no_cuda:
        config.training.device = "cpu"
    
    print(f"Device: {config.training.device}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(config, seed, subset_size=args.subset, quick=args.quick)
    
    # Load model
    print("\nLoading Sentence-BERT model...")
    model = SentenceTransformer(config.model.sbert_model_name, device=config.training.device)
    
    # Create save directory
    save_dir = Path(args.save_dir) / f"seed_{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create callbacks
    callbacks = [
        EarlyStopping(
            patience=config.training.patience,
            min_delta=config.training.min_delta,
            monitor="val_loss",
            verbose=True
        ),
        ModelCheckpoint(
            save_dir=str(save_dir),
            monitor="val_loss",
            save_best_only=True,
            filename="best_model",
            verbose=True
        ),
        TensorBoardCallback(log_dir="logs/sbert")
    ]
    
    # Create trainer
    trainer = TripletTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        callbacks=callbacks,
        device=config.training.device,
        config=config.training
    )
    
    # Train
    print("\nStarting training...")
    result = trainer.train()
    
    # Print results
    print(f"\nTraining complete!")
    print(f"Best val loss: {result.best_val_loss:.4f} at epoch {result.best_epoch + 1}")
    print(f"Training time: {result.training_time:.1f}s")
    print(f"Model saved to: {save_dir}")
    
    return result


def main():
    args = parse_args()
    
    print("="*60)
    print("Sentence-BERT Fine-Tuning with Triplet Loss")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Margin: {args.margin}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Save directory: {args.save_dir}")
    
    results = {}
    
    for seed in args.seeds:
        result = train_single_seed(args, seed)
        results[seed] = result
    
    # Summary
    if len(args.seeds) > 1:
        print(f"\n{'='*60}")
        print("Multi-Seed Summary")
        print(f"{'='*60}")
        
        val_losses = [r.best_val_loss for r in results.values()]
        print(f"Val Loss: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}")
        
        for seed, result in results.items():
            print(f"  Seed {seed}: {result.best_val_loss:.4f}")


if __name__ == "__main__":
    main()
