"""
Loss functions and class imbalance handling for Faster R-CNN on IDD Detection.

Provides:
    - FocalLoss: alternative to cross-entropy for class imbalance
    - ClassWeightedLoss: per-class weighted cross-entropy
    - get_class_weights: load class weights from dataset_analysis.pkl

Class Imbalance Handling Strategies for M3, M5, M6, M7:
    1. Conservative undersampling: cap over-represented classes at 2.5x median frequency, preserving at least 70% of original images.
    2. Class-weighted loss: higher weight for rare classes, weights from dataset_analysis.pkl.
    3. Focal Loss: down-weight easy examples to focus on hard detections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import os


class FocalLoss(nn.Module):
    """
    Focal Loss for classification heads in Faster R-CNN.

    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    Reduces loss contribution from easy examples, focuses on hard ones.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        return focal_loss.mean()


class ClassWeightedCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss with per-class weights.
    weights: dict or tensor of shape (NUM_CLASSES,) with per-class weight values.
    """

    def __init__(self, weights: torch.Tensor, reduction: str = "mean"):
        super().__init__()
        self.weights = weights
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            inputs, targets, weight=self.weights, reduction=self.reduction
        )


def load_class_weights(pkl_path: str = "dataset_analysis.pkl") -> torch.Tensor:
    """
    Load per-class weights from dataset_analysis.pkl.
    Weights are inverse-frequency, normalized so average weight = 1.0.

    Returns:
        torch.Tensor of shape (NUM_CLASSES,) with per-class weights.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"dataset_analysis.pkl not found at {pkl_path}.\n"
            "Please run 'python analyze_dataset.py' first."
        )

    with open(pkl_path, "rb") as f:
        analysis = pickle.load(f)

    class_weights = analysis["class_weights"]
    from config import CLASSES

    weights_list = [class_weights[cls] for cls in CLASSES]
    weights_tensor = torch.tensor(weights_list, dtype=torch.float32)

    # Normalize so mean weight = 1.0 (keeps overall loss scale stable)
    weights_tensor = weights_tensor / weights_tensor.mean()

    return weights_tensor


def get_imbalance_loss_fn(
    pkl_path: str = "dataset_analysis.pkl", loss_type: str = "weighted"
) -> nn.Module:
    """
    Build a class-imbalance-aware loss function.

    Args:
        pkl_path: path to dataset_analysis.pkl
        loss_type: 'weighted' for class-weighted CE, 'focal' for Focal Loss

    Returns:
        nn.Module loss layer
    """
    if loss_type == "weighted":
        weights = load_class_weights(pkl_path)
        return ClassWeightedCrossEntropyLoss(weights)
    elif loss_type == "focal":
        return FocalLoss(alpha=0.25, gamma=2.0)
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Use 'weighted' or 'focal'.")
