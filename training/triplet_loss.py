# Triplet Margin Loss Implementation
# For contrastive learning with (anchor, positive, negative) triplets

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TripletMarginLoss(nn.Module):
    """
    Triplet Margin Loss for contrastive learning.
    
    Given triplets (anchor, positive, negative), this loss encourages:
    - distance(anchor, positive) < distance(anchor, negative) - margin
    
    The goal is to learn embeddings where same-topic texts are closer
    together than different-topic texts.
    """
    
    def __init__(
        self,
        margin: float = 0.5,
        distance_metric: str = "cosine",
        reduction: str = "mean"
    ):
        """
        Args:
            margin: Separation threshold between positive and negative distances
            distance_metric: "cosine" or "euclidean"
            reduction: "mean", "sum", or "none"
        """
        super().__init__()
        self.margin = margin
        self.distance_metric = distance_metric
        self.reduction = reduction
    
    def _cosine_distance(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine distance (1 - cosine_similarity).
        
        Args:
            x1: (batch, dim)
            x2: (batch, dim)
        
        Returns:
            Distances (batch,)
        """
        # Normalize
        x1_norm = F.normalize(x1, p=2, dim=1)
        x2_norm = F.normalize(x2, p=2, dim=1)
        
        # Cosine similarity
        cos_sim = (x1_norm * x2_norm).sum(dim=1)
        
        # Convert to distance
        return 1 - cos_sim
    
    def _euclidean_distance(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Compute Euclidean distance.
        
        Args:
            x1: (batch, dim)
            x2: (batch, dim)
        
        Returns:
            Distances (batch,)
        """
        return torch.norm(x1 - x2, p=2, dim=1)
    
    def _distance(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Compute distance based on configured metric"""
        if self.distance_metric == "cosine":
            return self._cosine_distance(x1, x2)
        elif self.distance_metric == "euclidean":
            return self._euclidean_distance(x1, x2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute triplet margin loss.
        
        Args:
            anchor: Anchor embeddings (batch, dim)
            positive: Positive embeddings (batch, dim)
            negative: Negative embeddings (batch, dim)
        
        Returns:
            Loss value (scalar if reduction != "none")
        """
        # Compute distances
        dist_pos = self._distance(anchor, positive)
        dist_neg = self._distance(anchor, negative)
        
        # Triplet loss: max(0, dist_pos - dist_neg + margin)
        losses = F.relu(dist_pos - dist_neg + self.margin)
        
        # Reduction
        if self.reduction == "mean":
            return losses.mean()
        elif self.reduction == "sum":
            return losses.sum()
        else:
            return losses
    
    def __repr__(self) -> str:
        return (
            f"TripletMarginLoss(margin={self.margin}, "
            f"distance_metric='{self.distance_metric}', "
            f"reduction='{self.reduction}')"
        )


class OnlineTripletLoss(nn.Module):
    """
    Online Triplet Loss with in-batch mining.
    
    Instead of requiring pre-computed triplets, this loss mines
    triplets from a batch of (embedding, label) pairs.
    """
    
    def __init__(
        self,
        margin: float = 0.5,
        mining_strategy: str = "hard",
        distance_metric: str = "cosine"
    ):
        """
        Args:
            margin: Separation threshold
            mining_strategy: "hard", "semi-hard", or "all"
            distance_metric: "cosine" or "euclidean"
        """
        super().__init__()
        self.margin = margin
        self.mining_strategy = mining_strategy
        self.distance_metric = distance_metric
        self.base_loss = TripletMarginLoss(margin, distance_metric, reduction="none")
    
    def _pairwise_distance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute pairwise distances between all embeddings.
        
        Args:
            embeddings: (batch, dim)
        
        Returns:
            Distance matrix (batch, batch)
        """
        if self.distance_metric == "euclidean":
            # Using the identity: ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b
            dot_product = torch.mm(embeddings, embeddings.t())
            square_norm = torch.diag(dot_product)
            distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
            distances = F.relu(distances)  # Numerical stability
            return torch.sqrt(distances + 1e-8)
        else:  # cosine
            normalized = F.normalize(embeddings, p=2, dim=1)
            similarity = torch.mm(normalized, normalized.t())
            return 1 - similarity
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute online triplet loss with mining.
        
        Args:
            embeddings: Batch of embeddings (batch, dim)
            labels: Batch of labels (batch,)
        
        Returns:
            Loss value
        """
        batch_size = embeddings.size(0)
        
        # Compute pairwise distances
        pairwise_dist = self._pairwise_distance(embeddings)
        
        # For each anchor, find valid positive and negative
        labels = labels.view(-1, 1)
        
        # Mask for positive pairs: same label, different sample
        positive_mask = (labels == labels.t()).float()
        positive_mask.fill_diagonal_(0)  # Exclude self
        
        # Mask for negative pairs: different label
        negative_mask = (labels != labels.t()).float()
        
        if self.mining_strategy == "hard":
            # Hardest positive: furthest same-label sample
            # Set non-positive distances to 0
            positive_dist = pairwise_dist * positive_mask
            hardest_positive_dist, _ = positive_dist.max(dim=1)
            
            # Hardest negative: closest different-label sample
            # Set non-negative distances to large value
            negative_dist = pairwise_dist + (1 - negative_mask) * 1e9
            hardest_negative_dist, _ = negative_dist.min(dim=1)
            
            # Triplet loss
            losses = F.relu(hardest_positive_dist - hardest_negative_dist + self.margin)
            
            # Only count if valid triplet exists
            valid_triplets = (positive_mask.sum(dim=1) > 0) & (negative_mask.sum(dim=1) > 0)
            losses = losses * valid_triplets.float()
            
            num_valid = valid_triplets.sum().clamp(min=1)
            return losses.sum() / num_valid
        
        elif self.mining_strategy == "all":
            # All valid triplets
            # Create 3D tensor of triplet losses
            anchorpositive_dist = pairwise_dist.unsqueeze(2)
            anchornegative_dist = pairwise_dist.unsqueeze(1)
            
            triplet_loss = anchorpositive_dist - anchornegative_dist + self.margin
            triplet_loss = F.relu(triplet_loss)
            
            # Valid triplet mask
            mask = positive_mask.unsqueeze(2) * negative_mask.unsqueeze(1)
            triplet_loss = triplet_loss * mask
            
            # Average over valid triplets
            num_valid = mask.sum().clamp(min=1)
            return triplet_loss.sum() / num_valid
        
        else:
            raise ValueError(f"Unknown mining strategy: {self.mining_strategy}")


if __name__ == "__main__":
    # Test the loss functions
    print("Testing TripletMarginLoss...")
    
    loss_fn = TripletMarginLoss(margin=0.5, distance_metric="cosine")
    
    # Create dummy embeddings
    anchor = torch.randn(4, 384)
    positive = anchor + torch.randn(4, 384) * 0.1  # Similar to anchor
    negative = torch.randn(4, 384)  # Random (different)
    
    loss = loss_fn(anchor, positive, negative)
    print(f"Triplet loss: {loss.item():.4f}")
    
    # Test online triplet loss
    print("\nTesting OnlineTripletLoss...")
    
    online_loss_fn = OnlineTripletLoss(margin=0.5, mining_strategy="hard")
    
    embeddings = torch.randn(16, 384)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    
    loss = online_loss_fn(embeddings, labels)
    print(f"Online triplet loss (hard mining): {loss.item():.4f}")
