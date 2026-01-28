#!/usr/bin/env python3
"""
Evaluate All Models

Runs a 4-way comparison of Base/Fine-Tuned SBERT and FinBERT
with statistical analysis (confidence intervals, t-tests).

Usage:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --seeds 42 123 456 789 1024
    python scripts/evaluate_all.py --sbert_path saved_models/sbert/seed_42/best_model
"""

import sys
from pathlib import Path
import argparse
import json

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from config.config import get_config
from data.twitter_finance import load_twitter_finance_data
from models.sbert_encoder import SBERTEncoder, FineTunedSBERTEncoder
from models.finbert_encoder import FinBERTEncoder, FineTunedFinBERTEncoder
from evaluation.evaluator import RetrievalEvaluator, format_results_table
from evaluation.statistical_analysis import (
    StatisticalAnalyzer, 
    format_statistics_table, 
    format_comparison_table
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate all models")
    
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], 
                       help="Random seeds for evaluation")
    parser.add_argument("--num_queries", type=int, default=500,
                       help="Number of queries to evaluate")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size for encoding")
    parser.add_argument("--sbert_path", type=str, default=None,
                       help="Path to fine-tuned SBERT model")
    parser.add_argument("--finbert_path", type=str, default=None,
                       help="Path to fine-tuned FinBERT model")
    parser.add_argument("--output", type=str, default="evaluation_results.json",
                       help="Output file for results")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA")
    
    return parser.parse_args()


def load_models(args, device):
    """Load all models for evaluation"""
    config = get_config()
    models = {}
    
    print("\nLoading models...")
    
    # Base SBERT
    print("  Loading Base Sentence-BERT...")
    models["Base SBERT"] = SBERTEncoder(device=device)
    models["Base SBERT"].load()
    
    # Base FinBERT
    print("  Loading Base FinBERT...")
    models["Base FinBERT"] = FinBERTEncoder(device=device)
    models["Base FinBERT"].load()
    
    # Fine-tuned SBERT
    if args.sbert_path and Path(args.sbert_path).exists():
        print(f"  Loading Fine-Tuned SBERT from {args.sbert_path}...")
        models["Fine-Tuned SBERT"] = FineTunedSBERTEncoder(
            checkpoint_path=args.sbert_path,
            device=device
        )
        models["Fine-Tuned SBERT"].load()
    else:
        # Try default path
        default_sbert = Path("saved_models/sbert/seed_42/best_model")
        if default_sbert.exists():
            print(f"  Loading Fine-Tuned SBERT from {default_sbert}...")
            models["Fine-Tuned SBERT"] = FineTunedSBERTEncoder(
                checkpoint_path=str(default_sbert),
                device=device
            )
            models["Fine-Tuned SBERT"].load()
        else:
            print("  [SKIP] Fine-Tuned SBERT not found")
    
    # Fine-tuned FinBERT
    if args.finbert_path and Path(args.finbert_path).exists():
        print(f"  Loading Fine-Tuned FinBERT from {args.finbert_path}...")
        models["Fine-Tuned FinBERT"] = FineTunedFinBERTEncoder(
            checkpoint_path=args.finbert_path,
            device=device
        )
        models["Fine-Tuned FinBERT"].load()
    else:
        # Try default path
        default_finbert = Path("saved_models/finbert/seed_42/best_model")
        if default_finbert.exists():
            print(f"  Loading Fine-Tuned FinBERT from {default_finbert}...")
            models["Fine-Tuned FinBERT"] = FineTunedFinBERTEncoder(
                checkpoint_path=str(default_finbert),
                device=device
            )
            models["Fine-Tuned FinBERT"].load()
        else:
            print("  [SKIP] Fine-Tuned FinBERT not found")
    
    return models


def evaluate_single_seed(models, evaluator, seed, args):
    """Evaluate all models with a single seed"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    results = {}
    
    for model_name, encoder in models.items():
        print(f"\n  Evaluating {model_name}...")
        
        result = evaluator.evaluate(
            encoder=encoder,
            num_queries=args.num_queries,
            batch_size=args.batch_size,
            show_progress=False
        )
        
        # Extract key metrics (exclude std for per-seed results)
        metrics = {k: v for k, v in result.metrics.items() if not k.endswith("_std")}
        results[model_name] = metrics
        
        # Print summary
        p5 = metrics.get("p@5", 0)
        mrr = metrics.get("mrr", 0)
        ndcg10 = metrics.get("ndcg@10", 0)
        print(f"    P@5: {p5:.4f}, MRR: {mrr:.4f}, nDCG@10: {ndcg10:.4f}")
    
    return results


def main():
    args = parse_args()
    
    print("="*60)
    print("Model Evaluation: 4-Way Comparison")
    print("="*60)
    
    # Config
    config = get_config()
    device = "cpu" if args.no_cuda else config.training.device
    print(f"\nDevice: {device}")
    print(f"Seeds: {args.seeds}")
    print(f"Queries per seed: {args.num_queries}")
    
    # Load data
    print("\nLoading test data...")
    dataset = load_twitter_finance_data()
    
    # Create evaluator using test set
    evaluator = RetrievalEvaluator(
        corpus_texts=dataset.test["text"].tolist(),
        corpus_labels=dataset.test["label"].tolist(),
        k_values=[5, 10, 20]
    )
    
    print(f"Test corpus size: {len(dataset.test)}")
    
    # Load models
    models = load_models(args, device)
    print(f"\nModels to evaluate: {list(models.keys())}")
    
    # Multi-seed evaluation
    all_results = {model: {} for model in models.keys()}
    
    for seed in args.seeds:
        print(f"\n{'='*40}")
        print(f"Seed {seed}")
        print(f"{'='*40}")
        
        seed_results = evaluate_single_seed(models, evaluator, seed, args)
        
        for model_name, metrics in seed_results.items():
            all_results[model_name][seed] = metrics
    
    # Statistical analysis
    print(f"\n{'='*60}")
    print("Statistical Analysis")
    print(f"{'='*60}")
    
    analyzer = StatisticalAnalyzer()
    
    # Compute confidence intervals
    analysis = analyzer.analyze_multi_seed_results(all_results)
    
    print("\nResults with 95% Confidence Intervals:")
    print(format_statistics_table(analysis, metrics=["p@5", "p@10", "mrr", "ndcg@10"]))
    
    # Pairwise comparisons
    if len(models) > 1 and len(args.seeds) >= 2:
        comparisons = analyzer.pairwise_comparisons(all_results, metrics=["p@5", "mrr", "ndcg@10"])
        
        print("\nPairwise Statistical Comparisons:")
        print(format_comparison_table(comparisons))
    
    # Save results
    output_data = {
        "config": {
            "seeds": args.seeds,
            "num_queries": args.num_queries,
            "k_values": [5, 10, 20]
        },
        "results": all_results,
        "analysis": {
            model: {
                metric: {
                    "mean": stat.mean,
                    "std": stat.std,
                    "ci_lower": stat.ci_lower,
                    "ci_upper": stat.ci_upper
                }
                for metric, stat in metrics.items()
            }
            for model, metrics in analysis.items()
        }
    }
    
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to: {args.output}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    
    # Find best model for each metric
    for metric in ["p@5", "mrr", "ndcg@10"]:
        best_model = None
        best_value = -1
        
        for model, metrics in analysis.items():
            if metric in metrics and metrics[metric].mean > best_value:
                best_value = metrics[metric].mean
                best_model = model
        
        if best_model:
            ci = analysis[best_model][metric]
            print(f"Best {metric}: {best_model} ({ci.mean:.4f} ± {(ci.ci_upper - ci.ci_lower)/2:.4f})")


if __name__ == "__main__":
    main()
