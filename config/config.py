# Financial Semantic Search System
# Configuration for hyperparameters, paths, and model settings

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import torch


@dataclass
class PathConfig:
    """Paths configuration"""
    project_root: Path = Path(__file__).parent.parent
    data_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data_cache")
    models_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "saved_models")
    logs_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "logs")
    index_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "indices")
    
    # Historical headlines - user should update this path
    headlines_path: Optional[Path] = None
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        for dir_path in [self.data_dir, self.models_dir, self.logs_dir, self.index_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Model configuration"""
    # Base model identifiers
    sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    finbert_model_name: str = "yiyanghkust/finbert-tone"
    
    # Embedding dimensions
    sbert_dim: int = 384
    finbert_dim: int = 768
    
    # Maximum sequence length
    max_seq_length: int = 128


@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    # Triplet loss
    margin: float = 0.5
    
    # Optimizer
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # Training
    epochs: int = 5
    batch_size: int = 32
    eval_batch_size: int = 64
    
    # Multi-seed evaluation
    random_seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    
    # Early stopping
    patience: int = 3
    min_delta: float = 0.001
    
    # Device
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    
    # Gradient accumulation for memory efficiency
    gradient_accumulation_steps: int = 1


@dataclass
class EvaluationConfig:
    """Evaluation settings"""
    # Retrieval metrics
    k_values: List[int] = field(default_factory=lambda: [5, 10, 20])
    
    # Statistical analysis
    confidence_level: float = 0.95
    
    # Number of query samples for evaluation
    num_eval_queries: int = 500


@dataclass
class SearchConfig:
    """Search engine settings"""
    # FAISS index
    index_type: str = "IVF"  # or "Flat" for exact search
    nlist: int = 1000  # Number of clusters for IVF
    nprobe: int = 50   # Number of clusters to search
    
    # Search
    top_k: int = 10


@dataclass
class Config:
    """Master configuration"""
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    
    # Twitter Financial News dataset
    dataset_name: str = "zeroshot/twitter-financial-news-topic"
    
    # Topic labels mapping (LABEL_0 to LABEL_19)
    topic_labels: dict = field(default_factory=lambda: {
        0: "Analyst Update",
        1: "Fed | Central Banks",
        2: "Company | Product News",
        3: "Treasuries | Corporate Debt",
        4: "Dividend",
        5: "Earnings",
        6: "Energy | Oil",
        7: "Financials",
        8: "Currencies",
        9: "General News | Opinion",
        10: "Gold | Metals | Materials",
        11: "IPO",
        12: "Legal | Regulation",
        13: "M&A | Investments",
        14: "Macro",
        15: "Markets",
        16: "Politics",
        17: "Personnel Change",
        18: "Stock Commentary",
        19: "Stock Movement",
    })


# Global config instance
config = Config()


def get_config() -> Config:
    """Get the global configuration"""
    return config


def set_headlines_path(path: str) -> None:
    """Set the path to historical headlines dataset"""
    config.paths.headlines_path = Path(path)
