#!/usr/bin/env python3
"""
Train FinBERT with Triplet Loss

Fine-tunes yiyanghkust/finbert-tone on the Twitter Financial News dataset
using triplet loss for topic-based semantic similarity.

Usage:
    python scripts/train_finbert.py --epochs 5 --batch_size 16
    python scripts/train_finbert.py --seeds 42 123 456 --quick
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from config.config import get_config
from data.twitter_finance import load_twitter_finance_data
from data.triplet_generator import TripletGenerator, TripletDataset, triplet_collate_fn
from training.triplet_loss import TripletMarginLoss
from training.callbacks import EarlyStopping, ModelCheckpoint, TrainingState, CallbackHandler


class FinBERTForTriplet(nn.Module):
    """FinBERT model wrapper for triplet loss training"""
    
    def __init__(self, model_name: str, device: str = "cpu"):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.device = device
        self.model.to(device)
    
    def mean_pooling(self, token_embeddings, attention_mask):
        """Mean pooling over token embeddings"""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def encode(self, texts, convert_to_tensor=True, show_progress_bar=False):
        """Encode texts to embeddings"""
        self.eval()
        
        with torch.no_grad():
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            outputs = self.model(**encoded)
            embeddings = self.mean_pooling(outputs.last_hidden_state, encoded['attention_mask'])
            
            # Normalize
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings
    
    def forward(self, texts):
        """Forward pass for training"""
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        
        outputs = self.model(**encoded)
        embeddings = self.mean_pooling(outputs.last_hidden_state, encoded['attention_mask'])
        
        # Normalize
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings
    
    def save(self, path):
        """Save model and tokenizer"""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
    
    def parameters(self):
        return self.model.parameters()


def parse_args():
    parser = argparse.ArgumentParser(description="Train FinBERT with triplet loss")
    
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (smaller for FinBERT)")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--margin", type=float, default=0.5, help="Triplet loss margin")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds")
    parser.add_argument("--save_dir", type=str, default="saved_models/finbert", help="Save directory")
    parser.add_argument("--subset", type=int, default=4000, help="Number of training samples to use")
    parser.add_argument("--quick", action="store_true", help="Quick test with small subset")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA")
    parser.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps")
    
    return parser.parse_args()


def train_epoch(model, dataloader, loss_fn, optimizer, scheduler, device, grad_accum=1):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training")
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(pbar):
        anchors = batch["anchor"]
        positives = batch["positive"]
        negatives = batch["negative"]
        
        # Forward pass
        anchor_emb = model(anchors)
        positive_emb = model(positives)
        negative_emb = model(negatives)
        
        # Compute loss
        loss = loss_fn(anchor_emb, positive_emb, negative_emb)
        loss = loss / grad_accum
        loss.backward()
        
        if (batch_idx + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        batch_loss = loss.item() * grad_accum
        total_loss += batch_loss
        num_batches += 1
        
        pbar.set_postfix({"loss": f"{batch_loss:.4f}"})
    
    return total_loss / num_batches


@torch.no_grad()
def validate(model, dataloader, loss_fn, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        anchors = batch["anchor"]
        positives = batch["positive"]
        negatives = batch["negative"]
        
        anchor_emb = model(anchors)
        positive_emb = model(positives)
        negative_emb = model(negatives)
        
        loss = loss_fn(anchor_emb, positive_emb, negative_emb)
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def train_single_seed(args, seed):
    """Train with a single seed"""
    print(f"\n{'='*60}")
    print(f"Training FinBERT with seed {seed}")
    print(f"{'='*60}\n")
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Get config
    config = get_config()
    device = "cpu" if args.no_cuda else config.training.device
    print(f"Device: {device}")
    
    # Load dataset
    print("Loading Twitter Financial News dataset...")
    dataset = load_twitter_finance_data()
    
    if args.quick:
        dataset.train = dataset.train.head(300)
        dataset.validation = dataset.validation.head(100)
    elif args.subset and args.subset < len(dataset.train):
        # Stratified sampling to maintain topic distribution
        dataset.train = dataset.train.groupby('label', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), args.subset // 20), random_state=seed)
        ).reset_index(drop=True)
        val_size = min(len(dataset.validation), args.subset // 4)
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
    train_triplets = train_generator.generate_triplets(triplets_per_anchor=1)
    val_triplets = val_generator.generate_triplets(triplets_per_anchor=1)
    
    print(f"Train triplets: {len(train_triplets)}")
    print(f"Validation triplets: {len(val_triplets)}")
    
    # Create dataloaders
    train_dataset = TripletDataset(train_triplets, return_labels=True)
    val_dataset = TripletDataset(val_triplets, return_labels=True)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=triplet_collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=triplet_collate_fn,
        num_workers=0
    )
    
    # Load model
    print("\nLoading FinBERT model...")
    model = FinBERTForTriplet(config.model.finbert_model_name, device=device)
    
    # Loss function
    loss_fn = TripletMarginLoss(margin=args.margin, distance_metric="cosine")
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # Scheduler
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Create save directory
    save_dir = Path(args.save_dir) / f"seed_{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Callbacks
    callbacks = [
        EarlyStopping(patience=3, min_delta=0.001, monitor="val_loss", verbose=True),
        ModelCheckpoint(save_dir=str(save_dir), monitor="val_loss", save_best_only=True, filename="best_model"),
        TensorBoardCallback(log_dir="logs/finbert")
    ]
    
    # Training loop
    trainer = TripletTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        callbacks=callbacks,
        device=device,
        config=config.training
    )
    
    print("\nStarting training...")
    result = trainer.train()
    
    return {
        "best_val_loss": result.best_val_loss,
        "best_epoch": result.best_epoch,
        "history": result.history
    }


def main():
    args = parse_args()
    
    print("="*60)
    print("FinBERT Fine-Tuning with Triplet Loss")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation: {args.grad_accum}")
    print(f"  Effective batch size: {args.batch_size * args.grad_accum}")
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
        
        val_losses = [r["best_val_loss"] for r in results.values()]
        print(f"Val Loss: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}")
        
        for seed, result in results.items():
            print(f"  Seed {seed}: {result['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
