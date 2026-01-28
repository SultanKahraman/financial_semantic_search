# Training Callbacks
# Early stopping and model checkpointing

import sys
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass
import json
import shutil

import torch


@dataclass
class TrainingState:
    """Container for training state"""
    epoch: int = 0
    step: int = 0
    best_metric: float = float('inf')
    best_epoch: int = 0
    patience_counter: int = 0
    should_stop: bool = False


class Callback:
    """Base callback class"""
    
    def on_train_begin(self, state: TrainingState) -> None:
        pass
    
    def on_train_end(self, state: TrainingState) -> None:
        pass
    
    def on_epoch_begin(self, state: TrainingState, epoch: int) -> None:
        pass
    
    def on_epoch_end(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float]
    ) -> None:
        pass
    
    def on_batch_begin(self, state: TrainingState, batch_idx: int) -> None:
        pass
    
    def on_batch_end(
        self,
        state: TrainingState,
        batch_idx: int,
        loss: float
    ) -> None:
        pass


class EarlyStopping(Callback):
    """
    Stop training when monitored metric stops improving.
    
    Args:
        patience: Number of epochs with no improvement to wait
        min_delta: Minimum change to qualify as improvement
        monitor: Metric to monitor (default: validation loss)
        mode: "min" (lower is better) or "max" (higher is better)
    """
    
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.001,
        monitor: str = "val_loss",
        mode: str = "min",
        verbose: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.verbose = verbose
        
        self._best_value: Optional[float] = None
        self._counter = 0
    
    def _is_improvement(self, current: float, best: float) -> bool:
        """Check if current value is an improvement"""
        if self.mode == "min":
            return current < best - self.min_delta
        else:
            return current > best + self.min_delta
    
    def on_train_begin(self, state: TrainingState) -> None:
        self._best_value = None
        self._counter = 0
    
    def on_epoch_end(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float]
    ) -> None:
        if self.monitor not in metrics:
            return
        
        current = metrics[self.monitor]
        
        if self._best_value is None:
            self._best_value = current
            state.best_metric = current
            state.best_epoch = epoch
        elif self._is_improvement(current, self._best_value):
            self._best_value = current
            state.best_metric = current
            state.best_epoch = epoch
            self._counter = 0
        else:
            self._counter += 1
            state.patience_counter = self._counter
            
            if self.verbose:
                print(f"EarlyStopping: No improvement for {self._counter}/{self.patience} epochs")
            
            if self._counter >= self.patience:
                state.should_stop = True
                if self.verbose:
                    print(f"EarlyStopping: Stopping training at epoch {epoch}")


class ModelCheckpoint(Callback):
    """
    Save model checkpoints during training.
    
    Args:
        save_dir: Directory to save checkpoints
        monitor: Metric to monitor for best model
        mode: "min" or "max"
        save_best_only: Only save when metric improves
        filename: Checkpoint filename template
    """
    
    def __init__(
        self,
        save_dir: str,
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        filename: str = "checkpoint_epoch_{epoch}",
        verbose: bool = True
    ):
        self.save_dir = Path(save_dir)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.filename = filename
        self.verbose = verbose
        
        self._best_value: Optional[float] = None
        self._best_path: Optional[Path] = None
        
        # Create directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def _is_improvement(self, current: float, best: float) -> bool:
        """Check if current value is an improvement"""
        if self.mode == "min":
            return current < best
        else:
            return current > best
    
    def _save_checkpoint(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float],
        model: Any,
        is_best: bool = False
    ) -> Path:
        """Save a checkpoint"""
        # Generate filename
        filename = self.filename.format(epoch=epoch)
        save_path = self.save_dir / filename
        
        # Save model
        if hasattr(model, 'save'):
            model.save(str(save_path))
        elif hasattr(model, 'save_pretrained'):
            model.save_pretrained(str(save_path))
        else:
            # Assume it's a torch model
            torch.save(model.state_dict(), save_path)
        
        # Save training state
        state_path = self.save_dir / f"{filename}_state.json"
        with open(state_path, 'w') as f:
            json.dump({
                'epoch': epoch,
                'step': state.step,
                'metrics': metrics,
                'is_best': is_best
            }, f, indent=2)
        
        if self.verbose:
            prefix = "[BEST] " if is_best else ""
            print(f"{prefix}Saved checkpoint: {save_path}")
        
        return save_path
    
    def on_train_begin(self, state: TrainingState) -> None:
        self._best_value = None
        self._best_path = None
    
    def on_epoch_end(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float],
        model: Any = None
    ) -> None:
        if model is None:
            return
        
        if self.monitor not in metrics:
            if not self.save_best_only:
                self._save_checkpoint(state, epoch, metrics, model, is_best=False)
            return
        
        current = metrics[self.monitor]
        is_best = False
        
        if self._best_value is None:
            self._best_value = current
            is_best = True
        elif self._is_improvement(current, self._best_value):
            self._best_value = current
            is_best = True
            
            # Remove previous best if save_best_only
            if self.save_best_only and self._best_path is not None:
                if self._best_path.exists():
                    if self._best_path.is_dir():
                        shutil.rmtree(self._best_path)
                    else:
                        self._best_path.unlink()
        
        if is_best or not self.save_best_only:
            save_path = self._save_checkpoint(state, epoch, metrics, model, is_best)
            if is_best:
                self._best_path = save_path
    
    @property
    def best_model_path(self) -> Optional[Path]:
        """Get path to best model"""
        return self._best_path


class TensorBoardCallback(Callback):
    """Log metrics to TensorBoard"""
    
    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir)
    
    def on_batch_end(
        self,
        state: TrainingState,
        batch_idx: int,
        loss: float
    ) -> None:
        self.writer.add_scalar("train/batch_loss", loss, state.step)
    
    def on_epoch_end(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float]
    ) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(f"metrics/{name}", value, epoch)
    
    def on_train_end(self, state: TrainingState) -> None:
        self.writer.close()


class CallbackHandler:
    """Manages multiple callbacks"""
    
    def __init__(self, callbacks: list = None):
        self.callbacks = callbacks or []
    
    def add(self, callback: Callback) -> None:
        self.callbacks.append(callback)
    
    def on_train_begin(self, state: TrainingState) -> None:
        for cb in self.callbacks:
            cb.on_train_begin(state)
    
    def on_train_end(self, state: TrainingState) -> None:
        for cb in self.callbacks:
            cb.on_train_end(state)
    
    def on_epoch_begin(self, state: TrainingState, epoch: int) -> None:
        for cb in self.callbacks:
            cb.on_epoch_begin(state, epoch)
    
    def on_epoch_end(
        self,
        state: TrainingState,
        epoch: int,
        metrics: Dict[str, float],
        **kwargs
    ) -> None:
        for cb in self.callbacks:
            if isinstance(cb, ModelCheckpoint):
                cb.on_epoch_end(state, epoch, metrics, **kwargs)
            else:
                cb.on_epoch_end(state, epoch, metrics)
    
    def on_batch_begin(self, state: TrainingState, batch_idx: int) -> None:
        for cb in self.callbacks:
            cb.on_batch_begin(state, batch_idx)
    
    def on_batch_end(
        self,
        state: TrainingState,
        batch_idx: int,
        loss: float
    ) -> None:
        for cb in self.callbacks:
            cb.on_batch_end(state, batch_idx, loss)


if __name__ == "__main__":
    # Test callbacks
    print("Testing callbacks...")
    
    state = TrainingState()
    
    early_stopping = EarlyStopping(patience=2, min_delta=0.01)
    checkpoint = ModelCheckpoint("/tmp/checkpoints", save_best_only=True)
    
    handler = CallbackHandler([early_stopping, checkpoint])
    
    handler.on_train_begin(state)
    
    # Simulate training epochs with improving then stagnating loss
    losses = [1.0, 0.8, 0.6, 0.59, 0.58, 0.58, 0.58]
    
    for epoch, val_loss in enumerate(losses):
        metrics = {"val_loss": val_loss}
        handler.on_epoch_end(state, epoch, metrics)
        
        print(f"Epoch {epoch}: val_loss={val_loss:.2f}, should_stop={state.should_stop}")
        
        if state.should_stop:
            break
    
    handler.on_train_end(state)
    
    print(f"\nBest metric: {state.best_metric:.4f} at epoch {state.best_epoch}")
