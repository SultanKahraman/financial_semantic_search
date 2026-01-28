# Retrieval Evaluator
# Evaluate model performance on retrieval tasks

import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import get_config
from evaluation.metrics import compute_retrieval_metrics, aggregate_metrics
from models.base_encoder import BaseEncoder


@dataclass
class EvaluationResult:
    """Container for evaluation results"""
    model_name: str
    metrics: Dict[str, float]
    per_query_metrics: List[Dict[str, float]]
    num_queries: int
    corpus_size: int


class RetrievalEvaluator:
    """
    Evaluate retrieval performance of embedding models.
    
    Uses the test set to evaluate how well models retrieve
    same-topic documents given a query.
    """
    
    def __init__(
        self,
        corpus_texts: List[str],
        corpus_labels: List[int],
        query_texts: Optional[List[str]] = None,
        query_labels: Optional[List[int]] = None,
        k_values: Optional[List[int]] = None
    ):
        """
        Args:
            corpus_texts: All documents to search over
            corpus_labels: Topic labels for corpus documents
            query_texts: Query texts (if None, samples from corpus)
            query_labels: Topic labels for queries
            k_values: List of K values for metrics
        """
        config = get_config()
        
        self.corpus_texts = corpus_texts
        self.corpus_labels = np.array(corpus_labels)
        
        # Use separate queries or sample from corpus
        if query_texts is not None:
            self.query_texts = query_texts
            self.query_labels = np.array(query_labels)
        else:
            self.query_texts = corpus_texts
            self.query_labels = self.corpus_labels
        
        self.k_values = k_values or config.evaluation.k_values
    
    def _get_relevance(
        self,
        query_idx: int,
        result_indices: np.ndarray,
        exclude_self: bool = True
    ) -> np.ndarray:
        """
        Determine relevance of retrieved documents.
        
        A document is relevant if it has the same topic label as the query.
        
        Args:
            query_idx: Index of the query
            result_indices: Indices of retrieved documents
            exclude_self: Exclude the query itself from results
        
        Returns:
            Boolean array of relevance labels
        """
        query_label = self.query_labels[query_idx]
        result_labels = self.corpus_labels[result_indices]
        
        relevant = result_labels == query_label
        
        if exclude_self:
            # Exclude exact match (query appearing in corpus)
            relevant[result_indices == query_idx] = False
        
        return relevant
    
    def evaluate(
        self,
        encoder: BaseEncoder,
        num_queries: Optional[int] = None,
        batch_size: int = 64,
        show_progress: bool = True
    ) -> EvaluationResult:
        """
        Evaluate an encoder on the retrieval task.
        
        Args:
            encoder: Encoder to evaluate
            num_queries: Number of queries to use (None = all)
            batch_size: Batch size for encoding
            show_progress: Show progress bar
        
        Returns:
            EvaluationResult with metrics
        """
        config = get_config()
        num_queries = num_queries or config.evaluation.num_eval_queries
        num_queries = min(num_queries, len(self.query_texts))
        
        # Encode corpus
        if show_progress:
            print(f"Encoding corpus ({len(self.corpus_texts)} documents)...")
        
        corpus_embeddings = encoder.encode(
            self.corpus_texts,
            batch_size=batch_size,
            show_progress=show_progress,
            normalize=True
        )
        
        # Sample queries
        query_indices = np.random.choice(
            len(self.query_texts),
            size=num_queries,
            replace=False
        )
        
        # Encode queries
        selected_queries = [self.query_texts[i] for i in query_indices]
        
        if show_progress:
            print(f"Encoding queries ({len(selected_queries)} queries)...")
        
        query_embeddings = encoder.encode_queries(
            selected_queries,
            batch_size=batch_size
        )
        
        # Compute similarities
        # query_embeddings: (num_queries, dim)
        # corpus_embeddings: (corpus_size, dim)
        similarities = np.dot(query_embeddings, corpus_embeddings.T)
        
        # Evaluate each query
        all_metrics = []
        max_k = max(self.k_values)
        
        iterator = range(len(query_indices))
        if show_progress:
            iterator = tqdm(iterator, desc="Evaluating queries")
        
        for i in iterator:
            query_idx = query_indices[i]
            
            # Get top-K results
            sim_scores = similarities[i]
            top_indices = np.argsort(sim_scores)[::-1][:max_k + 1]  # +1 for self
            
            # Get relevance labels
            relevant = self._get_relevance(query_idx, top_indices, exclude_self=True)
            
            # Remove self from results if present
            mask = top_indices != query_idx
            relevant = relevant[mask][:max_k]
            
            # Compute metrics
            total_relevant = np.sum(self.corpus_labels == self.query_labels[query_idx]) - 1  # -1 for self
            metrics = compute_retrieval_metrics(
                relevant=relevant,
                k_values=self.k_values,
                total_relevant=total_relevant
            )
            all_metrics.append(metrics)
        
        # Aggregate
        aggregated = aggregate_metrics(all_metrics)
        
        return EvaluationResult(
            model_name=encoder.model_name,
            metrics=aggregated,
            per_query_metrics=all_metrics,
            num_queries=num_queries,
            corpus_size=len(self.corpus_texts)
        )
    
    def evaluate_multiple(
        self,
        encoders: Dict[str, BaseEncoder],
        num_queries: Optional[int] = None,
        batch_size: int = 64
    ) -> Dict[str, EvaluationResult]:
        """
        Evaluate multiple encoders.
        
        Args:
            encoders: Dict mapping model names to encoders
            num_queries: Number of queries to use
            batch_size: Batch size for encoding
        
        Returns:
            Dict mapping model names to results
        """
        results = {}
        
        for name, encoder in encoders.items():
            print(f"\n{'='*60}")
            print(f"Evaluating: {name}")
            print(f"{'='*60}\n")
            
            result = self.evaluate(
                encoder=encoder,
                num_queries=num_queries,
                batch_size=batch_size
            )
            result.model_name = name
            results[name] = result
        
        return results


def format_results_table(
    results: Dict[str, EvaluationResult],
    metrics: Optional[List[str]] = None
) -> str:
    """
    Format results as a markdown table.
    
    Args:
        results: Dict of evaluation results
        metrics: Metrics to include (None = all)
    
    Returns:
        Markdown table string
    """
    if not results:
        return ""
    
    # Get metrics to display
    first_result = list(results.values())[0]
    if metrics is None:
        # Exclude std metrics for cleaner table
        metrics = [k for k in first_result.metrics.keys() if not k.endswith("_std")]
    
    # Build header
    header = "| Model | " + " | ".join(metrics) + " |"
    separator = "|" + "|".join(["-" * 15] * (len(metrics) + 1)) + "|"
    
    # Build rows
    rows = []
    for name, result in results.items():
        values = [f"{result.metrics.get(m, 0):.4f}" for m in metrics]
        row = f"| {name} | " + " | ".join(values) + " |"
        rows.append(row)
    
    return "\n".join([header, separator] + rows)


if __name__ == "__main__":
    # Test the evaluator
    print("Testing RetrievalEvaluator...")
    
    # Create synthetic data
    np.random.seed(42)
    
    n_docs = 100
    n_topics = 5
    
    corpus_texts = [f"Document {i} about topic {i % n_topics}" for i in range(n_docs)]
    corpus_labels = [i % n_topics for i in range(n_docs)]
    
    # Create evaluator
    evaluator = RetrievalEvaluator(
        corpus_texts=corpus_texts,
        corpus_labels=corpus_labels,
        k_values=[5, 10]
    )
    
    print(f"Corpus size: {len(corpus_texts)}")
    print(f"Number of topics: {n_topics}")
    print(f"K values: {evaluator.k_values}")
    
    # Note: Would need an actual encoder to run full evaluation
    print("\nEvaluator created successfully!")
