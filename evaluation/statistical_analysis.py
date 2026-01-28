# Statistical Analysis for Multi-Seed Evaluation
# Confidence intervals, t-tests, and significance testing

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass
class StatisticalResult:
    """Container for statistical analysis results"""
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    n_samples: int


@dataclass
class ComparisonResult:
    """Container for pairwise comparison results"""
    model_a: str
    model_b: str
    metric: str
    mean_diff: float
    t_statistic: float
    p_value: float
    is_significant: bool
    effect_size: float  # Cohen's d


class StatisticalAnalyzer:
    """
    Perform statistical analysis on multi-seed evaluation results.
    
    Computes confidence intervals, performs significance tests,
    and calculates effect sizes for model comparisons.
    """
    
    def __init__(
        self,
        significance_level: float = 0.05,
        confidence_level: float = 0.95
    ):
        """
        Args:
            significance_level: Alpha for hypothesis tests
            confidence_level: Confidence level for intervals
        """
        self.alpha = significance_level
        self.confidence_level = confidence_level
    
    def compute_ci(
        self,
        values: np.ndarray,
        confidence: Optional[float] = None
    ) -> StatisticalResult:
        """
        Compute confidence interval for a set of values.
        
        Uses t-distribution for small sample sizes.
        
        Args:
            values: Array of values (e.g., metrics from multiple seeds)
            confidence: Confidence level (default: self.confidence_level)
        
        Returns:
            StatisticalResult with mean, std, and CI bounds
        """
        confidence = confidence or self.confidence_level
        values = np.asarray(values)
        n = len(values)
        
        mean = np.mean(values)
        std = np.std(values, ddof=1)  # Sample std
        se = std / np.sqrt(n)
        
        # t critical value
        t_crit = stats.t.ppf((1 + confidence) / 2, df=n-1)
        
        ci_lower = mean - t_crit * se
        ci_upper = mean + t_crit * se
        
        return StatisticalResult(
            mean=mean,
            std=std,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n_samples=n
        )
    
    def paired_t_test(
        self,
        values_a: np.ndarray,
        values_b: np.ndarray,
        alternative: str = "two-sided"
    ) -> Tuple[float, float]:
        """
        Perform paired t-test between two sets of values.
        
        Used when comparing the same metric across models
        evaluated on the same seeds.
        
        Args:
            values_a: Values from model A
            values_b: Values from model B
            alternative: "two-sided", "greater", or "less"
        
        Returns:
            (t_statistic, p_value)
        """
        values_a = np.asarray(values_a)
        values_b = np.asarray(values_b)
        
        t_stat, p_value = stats.ttest_rel(values_a, values_b, alternative=alternative)
        
        return t_stat, p_value
    
    def cohens_d(
        self,
        values_a: np.ndarray,
        values_b: np.ndarray
    ) -> float:
        """
        Compute Cohen's d effect size.
        
        Measures the standardized difference between two means.
        
        Interpretation:
        - |d| < 0.2: negligible
        - 0.2 <= |d| < 0.5: small
        - 0.5 <= |d| < 0.8: medium
        - |d| >= 0.8: large
        
        Args:
            values_a: Values from model A
            values_b: Values from model B
        
        Returns:
            Cohen's d (positive if A > B)
        """
        values_a = np.asarray(values_a)
        values_b = np.asarray(values_b)
        
        mean_a = np.mean(values_a)
        mean_b = np.mean(values_b)
        
        # Pooled standard deviation
        n_a = len(values_a)
        n_b = len(values_b)
        
        var_a = np.var(values_a, ddof=1)
        var_b = np.var(values_b, ddof=1)
        
        pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return (mean_a - mean_b) / pooled_std
    
    def compare_models(
        self,
        results_a: List[float],
        results_b: List[float],
        model_a_name: str,
        model_b_name: str,
        metric_name: str
    ) -> ComparisonResult:
        """
        Compare two models on a metric.
        
        Args:
            results_a: Metric values for model A (one per seed)
            results_b: Metric values for model B (one per seed)
            model_a_name: Name of model A
            model_b_name: Name of model B
            metric_name: Name of the metric
        
        Returns:
            ComparisonResult with statistical details
        """
        values_a = np.asarray(results_a)
        values_b = np.asarray(results_b)
        
        mean_diff = np.mean(values_a) - np.mean(values_b)
        t_stat, p_value = self.paired_t_test(values_a, values_b)
        effect = self.cohens_d(values_a, values_b)
        
        return ComparisonResult(
            model_a=model_a_name,
            model_b=model_b_name,
            metric=metric_name,
            mean_diff=mean_diff,
            t_statistic=t_stat,
            p_value=p_value,
            is_significant=p_value < self.alpha,
            effect_size=effect
        )
    
    def analyze_multi_seed_results(
        self,
        results: Dict[str, Dict[int, Dict[str, float]]],
        metrics: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, StatisticalResult]]:
        """
        Analyze results from multi-seed evaluation.
        
        Args:
            results: Nested dict: model_name -> seed -> metric -> value
            metrics: Metrics to analyze (None = all)
        
        Returns:
            Dict: model_name -> metric -> StatisticalResult
        """
        analysis = {}
        
        for model_name, seed_results in results.items():
            analysis[model_name] = {}
            
            # Get all available metrics
            available_metrics = set()
            for seed_data in seed_results.values():
                available_metrics.update(seed_data.keys())
            
            if metrics is not None:
                available_metrics = available_metrics & set(metrics)
            
            for metric in available_metrics:
                # Collect values across seeds
                values = [
                    seed_data[metric]
                    for seed_data in seed_results.values()
                    if metric in seed_data
                ]
                
                if values:
                    analysis[model_name][metric] = self.compute_ci(values)
        
        return analysis
    
    def pairwise_comparisons(
        self,
        results: Dict[str, Dict[int, Dict[str, float]]],
        metrics: Optional[List[str]] = None,
        baseline_model: Optional[str] = None
    ) -> List[ComparisonResult]:
        """
        Perform pairwise statistical comparisons between models.
        
        Args:
            results: Nested dict: model_name -> seed -> metric -> value
            metrics: Metrics to compare
            baseline_model: If provided, only compare against this model
        
        Returns:
            List of ComparisonResult for each pair and metric
        """
        comparisons = []
        model_names = list(results.keys())
        
        # Get common seeds and metrics
        common_seeds = set.intersection(*[
            set(seed_results.keys()) 
            for seed_results in results.values()
        ])
        
        if not common_seeds:
            return comparisons
        
        # Get available metrics
        available_metrics = set()
        for model_results in results.values():
            for seed_data in model_results.values():
                available_metrics.update(seed_data.keys())
        
        if metrics is not None:
            available_metrics = available_metrics & set(metrics)
        
        # Pairwise comparisons
        for i, model_a in enumerate(model_names):
            for model_b in model_names[i+1:]:
                if baseline_model and baseline_model not in (model_a, model_b):
                    continue
                
                for metric in available_metrics:
                    # Get values for common seeds
                    values_a = [
                        results[model_a][seed][metric]
                        for seed in common_seeds
                        if metric in results[model_a].get(seed, {})
                    ]
                    values_b = [
                        results[model_b][seed][metric]
                        for seed in common_seeds
                        if metric in results[model_b].get(seed, {})
                    ]
                    
                    if len(values_a) >= 2 and len(values_b) >= 2:
                        comparison = self.compare_models(
                            values_a, values_b,
                            model_a, model_b,
                            metric
                        )
                        comparisons.append(comparison)
        
        return comparisons


def format_statistics_table(
    analysis: Dict[str, Dict[str, StatisticalResult]],
    metrics: Optional[List[str]] = None
) -> str:
    """
    Format statistical analysis as markdown table.
    
    Args:
        analysis: Output from analyze_multi_seed_results
        metrics: Metrics to include
    
    Returns:
        Markdown table string
    """
    if not analysis:
        return ""
    
    # Get all metrics
    all_metrics = set()
    for model_data in analysis.values():
        all_metrics.update(model_data.keys())
    
    if metrics:
        all_metrics = all_metrics & set(metrics)
    
    all_metrics = sorted(all_metrics)
    
    # Build header
    header = "| Model | " + " | ".join(all_metrics) + " |"
    separator = "|" + "|".join(["-" * 20] * (len(all_metrics) + 1)) + "|"
    
    # Build rows with mean ± CI
    rows = []
    for model_name, model_data in analysis.items():
        values = []
        for metric in all_metrics:
            if metric in model_data:
                result = model_data[metric]
                ci_width = (result.ci_upper - result.ci_lower) / 2
                values.append(f"{result.mean:.4f}±{ci_width:.4f}")
            else:
                values.append("-")
        
        row = f"| {model_name} | " + " | ".join(values) + " |"
        rows.append(row)
    
    return "\n".join([header, separator] + rows)


def format_comparison_table(comparisons: List[ComparisonResult]) -> str:
    """
    Format pairwise comparisons as markdown table.
    
    Args:
        comparisons: List of ComparisonResult
    
    Returns:
        Markdown table string
    """
    if not comparisons:
        return ""
    
    header = "| Model A | Model B | Metric | Δ Mean | p-value | Effect Size | Sig.? |"
    separator = "|---------|---------|--------|--------|---------|-------------|-------|"
    
    rows = []
    for c in comparisons:
        sig = "✓" if c.is_significant else "-"
        row = (
            f"| {c.model_a} | {c.model_b} | {c.metric} | "
            f"{c.mean_diff:+.4f} | {c.p_value:.4f} | {c.effect_size:.2f} | {sig} |"
        )
        rows.append(row)
    
    return "\n".join([header, separator] + rows)


if __name__ == "__main__":
    # Test statistical analysis
    print("Testing StatisticalAnalyzer...")
    
    analyzer = StatisticalAnalyzer()
    
    # Simulate multi-seed results
    np.random.seed(42)
    
    results = {
        "Base SBERT": {
            42: {"p@5": 0.65, "p@10": 0.58, "mrr": 0.72},
            123: {"p@5": 0.67, "p@10": 0.59, "mrr": 0.74},
            456: {"p@5": 0.64, "p@10": 0.57, "mrr": 0.71},
            789: {"p@5": 0.66, "p@10": 0.58, "mrr": 0.73},
            1024: {"p@5": 0.65, "p@10": 0.58, "mrr": 0.72},
        },
        "Fine-Tuned SBERT": {
            42: {"p@5": 0.78, "p@10": 0.71, "mrr": 0.85},
            123: {"p@5": 0.80, "p@10": 0.73, "mrr": 0.87},
            456: {"p@5": 0.77, "p@10": 0.70, "mrr": 0.84},
            789: {"p@5": 0.79, "p@10": 0.72, "mrr": 0.86},
            1024: {"p@5": 0.78, "p@10": 0.71, "mrr": 0.85},
        },
    }
    
    # Analyze
    analysis = analyzer.analyze_multi_seed_results(results)
    
    print("\nStatistics with 95% CI:")
    print(format_statistics_table(analysis))
    
    # Pairwise comparisons
    comparisons = analyzer.pairwise_comparisons(results)
    
    print("\nPairwise Comparisons:")
    print(format_comparison_table(comparisons))
