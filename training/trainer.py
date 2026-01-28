# Triplet Trainer
# Training loop for fine-tuning models with triplet loss

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import time
import json

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR, ConstantLR
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config
from training.triplet_loss import TripletMarginLoss
from training.callbacks import (
    TrainingState, Callback, CallbackHandler,
    EarlyStopping, ModelCheckpoint, TensorBoardCallback
)


@dataclass
class TrainingResult:
    """Container for training results"""
    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    training_time: float
    history: Dict[str, List[float]]
    model_path: Optional[str] = None


class TripletTrainer:
    """
    Trainer for fine-tuning models with triplet loss.
    
    Supports both SentenceTransformer (SBERT) and raw transformer
    models (FinBERT) with triplet loss optimization.
    """
    
    def __init__(
        self,
        model: Any,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        loss_fn: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        callbacks: Optional[List[Callback]] = None,
        device: Optional[str] = None,
        config: Optional[Any] = None
    ):
        """
        Args:
            model: Model to train (SentenceTransformer or encoder)
            train_dataloader: Training DataLoader
            val_dataloader: Validation DataLoader
            loss_fn: Loss function (default: TripletMarginLoss)
            optimizer: Optimizer (default: AdamW)
            scheduler: Learning rate scheduler
            callbacks: List of callbacks
            device: Device to use
            config: Training configuration
        """
        self.cfg = config or get_config().training
        self.device = device or self.cfg.device
        
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # Model type detection (must be before optimizer creation)
        self._is_sentence_transformer = hasattr(model, 'encode')
        
        # Loss function
        self.loss_fn = loss_fn or TripletMarginLoss(
            margin=self.cfg.margin,
            distance_metric="cosine"
        )
        
        # Optimizer
        if optimizer is None:
            self.optimizer = self._create_optimizer()
        else:
            self.optimizer = optimizer
        
        # Scheduler
        if scheduler is None:
            self.scheduler = self._create_scheduler()
        else:
            self.scheduler = scheduler
        
        # Callbacks
        self.callback_handler = CallbackHandler(callbacks or [])
        
        # Training state
        self.state = TrainingState()
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": []
        }
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create AdamW optimizer with weight decay"""
        if self._is_sentence_transformer:
            # For SentenceTransformer
            params = self.model.parameters()
        else:
            # For raw transformer
            params = self.model.parameters()
        
        return AdamW(
            params,
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay
        )
    
    def _create_scheduler(self) -> Any:
        """Create learning rate scheduler with warmup"""
        total_steps = len(self.train_dataloader) * self.cfg.epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)
        
        # Linear warmup
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        # Constant after warmup (could also use cosine decay)
        main_scheduler = ConstantLR(
            self.optimizer,
            factor=1.0,
            total_iters=total_steps - warmup_steps
        )
        
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps]
        )
    
    def _encode_batch(self, texts: List[str]) -> torch.Tensor:
        """Encode a batch of texts with gradient tracking for training"""
        if self._is_sentence_transformer:
            # For training, we need to use the model's internal forward pass
            # to maintain gradient tracking (encode() returns detached tensors)
            tokenizer = self.model.tokenizer
            
            # Tokenize
            features = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.model.max_seq_length,
                return_tensors="pt"
            )
            features = {k: v.to(self.device) for k, v in features.items()}
            
            # Forward through all modules
            # SentenceTransformer is a Sequential of modules
            for module in self.model:
                features = module(features)
            
            # Get sentence embeddings
            embeddings = features["sentence_embedding"]
            return embeddings
        else:
            # Raw transformer needs tokenization
            tokenizer = getattr(self.model, 'tokenizer', None)
            if tokenizer is None:
                raise ValueError("Model must have a tokenizer attribute for raw transformer training")
            
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            outputs = self.model(**encoded)
            # Mean pooling
            attention_mask = encoded['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            
            return embeddings
    
    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch"""
        if self._is_sentence_transformer:
            self.model.train()
        else:
            self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {epoch + 1}/{self.cfg.epochs}",
            leave=True
        )
        
        for batch_idx, batch in enumerate(pbar):
            self.callback_handler.on_batch_begin(self.state, batch_idx)
            
            # Get texts
            anchors = batch["anchor"]
            positives = batch["positive"]
            negatives = batch["negative"]
            
            # Encode
            anchor_emb = self._encode_batch(anchors)
            positive_emb = self._encode_batch(positives)
            negative_emb = self._encode_batch(negatives)
            
            # Compute loss
            loss = self.loss_fn(anchor_emb, positive_emb, negative_emb)
            
            # Gradient accumulation
            loss = loss / self.cfg.gradient_accumulation_steps
            loss.backward()
            
            if (batch_idx + 1) % self.cfg.gradient_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters() if not self._is_sentence_transformer 
                    else self.model.parameters(),
                    max_norm=1.0
                )
                
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
            
            batch_loss = loss.item() * self.cfg.gradient_accumulation_steps
            total_loss += batch_loss
            num_batches += 1
            self.state.step += 1
            
            pbar.set_postfix({"loss": f"{batch_loss:.4f}"})
            
            self.callback_handler.on_batch_end(self.state, batch_idx, batch_loss)
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def _validate(self) -> float:
        """Validate the model"""
        if self.val_dataloader is None:
            return float('inf')
        
        if self._is_sentence_transformer:
            self.model.eval()
        else:
            self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_dataloader:
            anchors = batch["anchor"]
            positives = batch["positive"]
            negatives = batch["negative"]
            
            anchor_emb = self._encode_batch(anchors)
            positive_emb = self._encode_batch(positives)
            negative_emb = self._encode_batch(negatives)
            
            loss = self.loss_fn(anchor_emb, positive_emb, negative_emb)
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def train(self) -> TrainingResult:
        """
        Run the full training loop.
        
        Returns:
            TrainingResult with best epoch, losses, and history
        """
        start_time = time.time()
        
        self.callback_handler.on_train_begin(self.state)
        
        for epoch in range(self.cfg.epochs):
            self.state.epoch = epoch
            self.callback_handler.on_epoch_begin(self.state, epoch)
            
            # Train
            train_loss = self._train_epoch(epoch)
            self.history["train_loss"].append(train_loss)
            
            # Validate
            val_loss = self._validate()
            self.history["val_loss"].append(val_loss)
            
            print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
            
            # Callbacks
            metrics = {"train_loss": train_loss, "val_loss": val_loss}
            self.callback_handler.on_epoch_end(
                self.state, epoch, metrics, model=self.model
            )
            
            # Check early stopping
            if self.state.should_stop:
                print(f"Early stopping at epoch {epoch + 1}")
                break
        
        self.callback_handler.on_train_end(self.state)
        
        training_time = time.time() - start_time
        
        # Get best model path from checkpoint callback
        model_path = None
        for cb in self.callback_handler.callbacks:
            if isinstance(cb, ModelCheckpoint):
                model_path = str(cb.best_model_path) if cb.best_model_path else None
                break
        
        return TrainingResult(
            best_epoch=self.state.best_epoch,
            best_val_loss=self.state.best_metric if self.state.best_metric != float('inf') else min(self.history["val_loss"]),
            final_train_loss=self.history["train_loss"][-1],
            training_time=training_time,
            history=self.history,
            model_path=model_path
        )


def train_with_seed(
    model_factory: callable,
    train_data: Any,
    val_data: Any,
    seed: int,
    save_dir: str,
    config: Any = None
) -> Tuple[TrainingResult, str]:
    """
    Train a model with a specific random seed.
    
    Args:
        model_factory: Callable that returns a fresh model
        train_data: Training DataFrame
        val_data: Validation DataFrame
        seed: Random seed
        save_dir: Directory to save model
        config: Training configuration
    
    Returns:
        (TrainingResult, model_path)
    """
    import random
    from data.triplet_generator import create_triplet_dataloader
    
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    cfg = config or get_config().training
    
    # Create dataloaders
    train_loader = create_triplet_dataloader(
        train_data,
        batch_size=cfg.batch_size,
        seed=seed,
        shuffle=True
    )
    
    val_loader = create_triplet_dataloader(
        val_data,
        batch_size=cfg.eval_batch_size,
        seed=seed,
        shuffle=False
    )
    
    # Create model
    model = model_factory()
    
    # Create callbacks
    seed_save_dir = Path(save_dir) / f"seed_{seed}"
    callbacks = [
        EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta),
        ModelCheckpoint(str(seed_save_dir), monitor="val_loss", save_best_only=True)
    ]
    
    # Train
    trainer = TripletTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        callbacks=callbacks,
        config=cfg
    )
    
    result = trainer.train()
    
    return result, str(seed_save_dir)


def multi_seed_training(
    model_factory: callable,
    train_data: Any,
    val_data: Any,
    save_dir: str,
    seeds: Optional[List[int]] = None,
    config: Any = None
) -> Dict[int, TrainingResult]:
    """
    Train model with multiple random seeds for statistical robustness.
    
    Args:
        model_factory: Callable that returns a fresh model
        train_data: Training DataFrame
        val_data: Validation DataFrame
        save_dir: Directory to save models
        seeds: List of random seeds
        config: Training configuration
    
    Returns:
        Dict mapping seed to TrainingResult
    """
    cfg = config or get_config().training
    seeds = seeds or cfg.random_seeds
    
    results = {}
    
    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Training with seed {seed} ({i+1}/{len(seeds)})")
        print(f"{'='*60}\n")
        
        result, model_path = train_with_seed(
            model_factory=model_factory,
            train_data=train_data,
            val_data=val_data,
            seed=seed,
            save_dir=save_dir,
            config=cfg
        )
        
        result.model_path = model_path
        results[seed] = result
        
        print(f"\nSeed {seed} complete: best_val_loss={result.best_val_loss:.4f}")
    
    # Summary
    print(f"\n{'='*60}")
    print("Multi-seed Training Summary")
    print(f"{'='*60}")
    
    val_losses = [r.best_val_loss for r in results.values()]
    print(f"Val Loss: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}")
    
    return results


if __name__ == "__main__":
    # Test imports work
    print("Trainer module loaded successfully!")
    print(f"Device: {get_config().training.device}")
