# Evaluation Metrics for Information Retrieval
# Precision@K, Mean Reciprocal Rank, and nDCG@K

from typing import List, Union, Optional
import numpy as np


def precision_at_k(
    relevant: Union[List[bool], np.ndarray],
    k: int
) -> float:
    """
    Compute Precision@K.
    
    P@K = (number of relevant items in top K) / K
    
    Args:
        relevant: Binary relevance labels for ranked results
        k: Cutoff position
    
    Returns:
        Precision@K score (0.0 to 1.0)
    
    Example:
        >>> precision_at_k([True, False, True, False, True], k=3)
        0.6667  # 2 relevant in top 3
    """
    if len(relevant) == 0:
        return 0.0
    
    relevant = np.asarray(relevant)[:k]
    return np.sum(relevant) / min(k, len(relevant))


def recall_at_k(
    relevant: Union[List[bool], np.ndarray],
    total_relevant: int,
    k: int
) -> float:
    """
    Compute Recall@K.
    
    R@K = (number of relevant items in top K) / (total relevant items)
    
    Args:
        relevant: Binary relevance labels for ranked results
        total_relevant: Total number of relevant items in collection
        k: Cutoff position
    
    Returns:
        Recall@K score (0.0 to 1.0)
    """
    if total_relevant == 0:
        return 0.0
    
    relevant = np.asarray(relevant)[:k]
    return np.sum(relevant) / total_relevant


def average_precision(
    relevant: Union[List[bool], np.ndarray]
) -> float:
    """
    Compute Average Precision.
    
    AP = (1/R) * sum_{k=1}^{n} (P@k * rel_k)
    
    where R is total relevant items and rel_k is relevance at position k.
    
    Args:
        relevant: Binary relevance labels for ranked results
    
    Returns:
        Average precision score (0.0 to 1.0)
    """
    relevant = np.asarray(relevant)
    
    if np.sum(relevant) == 0:
        return 0.0
    
    # Compute precision at each relevant position
    precisions = []
    num_relevant = 0
    
    for i, is_rel in enumerate(relevant):
        if is_rel:
            num_relevant += 1
            precisions.append(num_relevant / (i + 1))
    
    return np.mean(precisions) if precisions else 0.0


def mrr(
    relevant: Union[List[bool], np.ndarray]
) -> float:
    """
    Compute Mean Reciprocal Rank (for a single query).
    
    MRR = 1 / rank of first relevant result
    
    For multiple queries, average the reciprocal ranks.
    
    Args:
        relevant: Binary relevance labels for ranked results
    
    Returns:
        Reciprocal rank (0.0 to 1.0)
    
    Example:
        >>> mrr([False, False, True, False])
        0.3333  # First relevant at position 3
    """
    relevant = np.asarray(relevant)
    
    # Find first relevant position (1-indexed)
    relevant_positions = np.where(relevant)[0]
    
    if len(relevant_positions) == 0:
        return 0.0
    
    first_relevant_rank = relevant_positions[0] + 1  # 1-indexed
    return 1.0 / first_relevant_rank


def dcg_at_k(
    relevance_scores: Union[List[float], np.ndarray],
    k: int
) -> float:
    """
    Compute Discounted Cumulative Gain at K.
    
    DCG@K = sum_{i=1}^{K} (2^rel_i - 1) / log2(i + 1)
    
    Args:
        relevance_scores: Graded relevance scores (can be binary 0/1)
        k: Cutoff position
    
    Returns:
        DCG@K score
    """
    relevance_scores = np.asarray(relevance_scores)[:k]
    
    if len(relevance_scores) == 0:
        return 0.0
    
    # Gains: 2^rel - 1 (for binary, this is just rel)
    gains = np.power(2, relevance_scores) - 1
    
    # Discounts: log2(position + 1)
    positions = np.arange(1, len(relevance_scores) + 1)
    discounts = np.log2(positions + 1)
    
    return np.sum(gains / discounts)


def ndcg_at_k(
    relevance_scores: Union[List[float], np.ndarray],
    k: int
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at K.
    
    nDCG@K = DCG@K / IDCG@K
    
    where IDCG is the ideal DCG (perfectly ranked results).
    
    Args:
        relevance_scores: Graded relevance scores
        k: Cutoff position
    
    Returns:
        nDCG@K score (0.0 to 1.0)
    
    Example:
        >>> ndcg_at_k([1, 0, 1, 0, 1], k=5)
        0.8234  # Good but not perfect ranking
    """
    relevance_scores = np.asarray(relevance_scores)
    
    # Compute actual DCG
    actual_dcg = dcg_at_k(relevance_scores, k)
    
    if actual_dcg == 0:
        return 0.0
    
    # Compute ideal DCG (sorted by relevance descending)
    ideal_scores = np.sort(relevance_scores)[::-1]
    ideal_dcg = dcg_at_k(ideal_scores, k)
    
    if ideal_dcg == 0:
        return 0.0
    
    return actual_dcg / ideal_dcg


def compute_retrieval_metrics(
    relevant: Union[List[bool], np.ndarray],
    k_values: List[int] = [5, 10, 20],
    total_relevant: Optional[int] = None
) -> dict:
    """
    Compute all retrieval metrics for a single query.
    
    Args:
        relevant: Binary relevance labels for ranked results
        k_values: List of K values for P@K and nDCG@K
        total_relevant: Total relevant items (for recall, optional)
    
    Returns:
        Dict with all metrics
    """
    relevant = np.asarray(relevant).astype(float)
    
    metrics = {
        "mrr": mrr(relevant.astype(bool)),
        "ap": average_precision(relevant.astype(bool)),
    }
    
    for k in k_values:
        metrics[f"p@{k}"] = precision_at_k(relevant.astype(bool), k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(relevant, k)
        
        if total_relevant is not None:
            metrics[f"r@{k}"] = recall_at_k(relevant.astype(bool), total_relevant, k)
    
    return metrics


def aggregate_metrics(
    all_metrics: List[dict]
) -> dict:
    """
    Aggregate metrics across multiple queries.
    
    Computes mean for each metric.
    
    Args:
        all_metrics: List of metric dicts from compute_retrieval_metrics
    
    Returns:
        Dict with aggregated (mean) metrics
    """
    if not all_metrics:
        return {}
    
    aggregated = {}
    keys = all_metrics[0].keys()
    
    for key in keys:
        values = [m[key] for m in all_metrics]
        aggregated[key] = np.mean(values)
        aggregated[f"{key}_std"] = np.std(values)
    
    return aggregated


if __name__ == "__main__":
    # Test metrics
    print("Testing retrieval metrics...")
    
    # Example: ranked results for a query
    # True = relevant, False = not relevant
    ranked_results = [True, False, True, False, False, True, False, False, False, True]
    
    print(f"\nRanked results: {ranked_results}")
    print(f"Total relevant: {sum(ranked_results)}")
    
    print(f"\nPrecision@5: {precision_at_k(ranked_results, 5):.4f}")
    print(f"Precision@10: {precision_at_k(ranked_results, 10):.4f}")
    print(f"MRR: {mrr(ranked_results):.4f}")
    print(f"Average Precision: {average_precision(ranked_results):.4f}")
    print(f"nDCG@5: {ndcg_at_k(ranked_results, 5):.4f}")
    print(f"nDCG@10: {ndcg_at_k(ranked_results, 10):.4f}")
    
    # All metrics at once
    print("\nAll metrics:")
    metrics = compute_retrieval_metrics(ranked_results, k_values=[5, 10])
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
