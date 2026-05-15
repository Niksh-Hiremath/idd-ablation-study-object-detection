"""
Visualization and results plotting script for Faster R-CNN training on IDD Detection.

Generates per-model and cross-model comparison plots.

Usage:
    python visualize_results.py --model model_00_baseline        # single model
    python visualize_results.py --all                            # all 8 models comparison

Per-model plots:
    - Loss vs epoch
    - mAP vs epoch
    - AP_S / AP_M / AP_L vs epoch
    - Classification report heatmap
    - Confusion matrix heatmap (per-class detection accuracy)

Cross-model plots (when --all):
    - Side-by-side mAP comparison across all 8 models
    - AP_S / AP_M / AP_L breakdown
    - Per-class AP comparison heatmap

Output:
    model_XX/results/  — per-model plots
    results/           — cross-model comparison plots
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

import config
from config import (
    MODEL_CONFIGS,
    get_model_config,
    get_results_dir,
    DATASET_ROOT,
    CLASSES,
)

# ------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------

sns.set_style("whitegrid")
MODEL_NAMES = list(MODEL_CONFIGS.keys())
MODEL_DISPLAY_NAMES = {
    "model_00_baseline": "M0 Baseline",
    "model_01_augmentation": "M1 +Aug",
    "model_02_small_bbox": "M2 +SmallBbox",
    "model_03_imbalance": "M3 +Imbalance",
    "model_04_aug_small_bbox": "M4 +Aug+SmallBbox",
    "model_05_aug_imbalance": "M5 +Aug+Imbalance",
    "model_06_small_bbox_imbalance": "M6 +SmallBbox+Imbalance",
    "model_07_aug_small_bbox_imbalance": "M7 Full",
}


# ------------------------------------------------------------------
# Individual model plotting
# ------------------------------------------------------------------


def load_metrics(model_name: str) -> dict:
    """Load metrics_history.pkl from a model's results dir."""
    results_dir = get_results_dir(model_name)
    pkl_path = results_dir / "metrics_history.pkl"
    json_path = results_dir / "metrics.json"

    history = None
    if pkl_path.exists():
        import pickle

        with open(pkl_path, "rb") as f:
            history = pickle.load(f)
    elif json_path.exists():
        with open(json_path, "r") as f:
            history = json.load(f)
    return history


def plot_loss_vs_epoch(model_name: str, history: dict, results_dir: Path):
    """Plot training loss vs epoch."""
    if not history or "train_loss" not in history:
        return

    epochs = history.get("epoch", [])
    losses = history.get("train_loss", [])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        epochs,
        losses,
        marker="o",
        linewidth=2,
        markersize=4,
        color="#E63946",
        label="Train Loss",
    )
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Training Loss", fontsize=12)
    ax.set_title(
        f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} — Training Loss vs Epoch",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = results_dir / "loss_vs_epoch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_map_vs_epoch(model_name: str, history: dict, results_dir: Path):
    """Plot mAP vs epoch."""
    if not history or "val_mAP@0.5" not in history:
        return

    epochs = history.get("epoch", [])
    mAP = history.get("val_mAP@0.5:0.95", [])
    mAP05 = history.get("val_mAP@0.5", [])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        epochs,
        mAP,
        marker="s",
        linewidth=2,
        markersize=4,
        color="#457B9D",
        label="mAP@0.5:0.95",
    )
    ax.plot(
        epochs,
        mAP05,
        marker="^",
        linewidth=2,
        markersize=4,
        color="#1D3557",
        label="mAP@0.5",
    )
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("mAP", fontsize=12)
    ax.set_title(
        f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} — Validation mAP vs Epoch",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = results_dir / "map_vs_epoch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_size_ap_vs_epoch(model_name: str, history: dict, results_dir: Path):
    """Plot AP_S / AP_M / AP_L vs epoch."""
    if not history or "val_AP_S" not in history:
        return

    epochs = history.get("epoch", [])
    ap_s = history.get("val_AP_S", [])
    ap_m = history.get("val_AP_M", [])
    ap_l = history.get("val_AP_L", [])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        epochs,
        ap_s,
        marker="o",
        linewidth=2,
        markersize=4,
        color="#2A9D8F",
        label="AP_S (small, <32²)",
    )
    ax.plot(
        epochs,
        ap_m,
        marker="s",
        linewidth=2,
        markersize=4,
        color="#E9C46A",
        label="AP_M (medium, 32²-96²)",
    )
    ax.plot(
        epochs,
        ap_l,
        marker="^",
        linewidth=2,
        markersize=4,
        color="#F4A261",
        label="AP_L (large, >96²)",
    )
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("AP", fontsize=12)
    ax.set_title(
        f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} — "
        "COCO Size-Based AP vs Epoch",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = results_dir / "ap_size_vs_epoch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_time_vs_epoch(model_name: str, history: dict, results_dir: Path):
    """Plot epoch time and total time vs epoch."""
    if not history or "epoch_time_s" not in history:
        return

    epochs = history.get("epoch", [])
    epoch_times = history.get("epoch_time_s", [])
    total_times = history.get("total_time_s", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Epoch time
    ax1.plot(
        epochs,
        epoch_times,
        marker="o",
        linewidth=2,
        markersize=4,
        color="#E76F51",
        label="Epoch time",
    )
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Seconds", fontsize=12)
    ax1.set_title("Time per Epoch", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Total time
    ax2.plot(
        epochs,
        total_times,
        marker="o",
        linewidth=2,
        markersize=4,
        color="#264653",
        label="Total time",
    )
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Seconds", fontsize=12)
    ax2.set_title("Cumulative Training Time", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(
        f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} — Training Time",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    path = results_dir / "time_vs_epoch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_classification_report(model_name: str, history: dict, results_dir: Path):
    """Plot per-class precision/recall/F1 heatmap from last epoch."""
    if not history or "per_class_AP" not in history:
        return

    last_per_class = history["per_class_AP"][-1] if history["per_class_AP"] else {}

    # classification_report is nested in per_class_AP for evaluation
    # For training history, we store per-class AP directly
    # Build heatmap from per-class AP
    if not last_per_class:
        return

    # Convert per_class_AP to matrix form (keys are 1-indexed: 1=class0, ..., 11=class10)
    ap_values = []
    for cls_idx in range(1, len(CLASSES) + 1):
        ap = last_per_class.get(cls_idx, last_per_class.get(str(cls_idx), 0.0))
        ap_values.append(ap)

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = LinearSegmentedColormap.from_list(
        "RdYlGn", ["#E63946", "#F1FAEE", "#2A9D8F"]
    )
    matrix = np.array(ap_values).reshape(-1, 1)
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES, fontsize=10)
    ax.set_xticks([0])
    ax.set_xticklabels(["AP"], fontsize=11)
    ax.set_title(
        f"{MODEL_DISPLAY_NAMES.get(model_name, model_name)} — Per-Class AP (Final Epoch)",
        fontsize=14,
        fontweight="bold",
    )

    for i, ap in enumerate(ap_values):
        ax.text(
            0,
            i,
            f"{ap:.3f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if ap < 0.5 else "black",
        )

    fig.colorbar(im, ax=ax, label="Average Precision")
    fig.tight_layout()
    path = results_dir / "classification_report.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_model(model_name: str):
    """Generate all per-model plots."""
    results_dir = get_results_dir(model_name)
    results_dir.mkdir(parents=True, exist_ok=True)

    history = load_metrics(model_name)
    if history is None:
        print(f"[WARNING] No metrics found for {model_name}, skipping plots.")
        return

    print(f"\nGenerating plots for {model_name}...")
    plot_loss_vs_epoch(model_name, history, results_dir)
    plot_map_vs_epoch(model_name, history, results_dir)
    plot_size_ap_vs_epoch(model_name, history, results_dir)
    plot_time_vs_epoch(model_name, history, results_dir)
    plot_classification_report(model_name, history, results_dir)


# ------------------------------------------------------------------
# Cross-model comparison
# ------------------------------------------------------------------


def plot_cross_model_map_comparison():
    """Bar chart comparing mAP@0.5 across all 8 models."""
    mAPs = []
    for mn in MODEL_NAMES:
        history = load_metrics(mn)
        if history and "val_mAP@0.5" in history:
            last_val = history["val_mAP@0.5"][-1] if history["val_mAP@0.5"] else 0.0
            mAPs.append(last_val)
        else:
            mAPs.append(0.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [
        "#8ECAE6",
        "#219EBC",
        "#12664F",
        "#034732",
        "#FFB703",
        "#FB8500",
        "#D62828",
        "#003049",
    ]

    bars = ax.bar(
        range(len(MODEL_NAMES)), mAPs, color=colors, edgecolor="black", linewidth=0.5
    )
    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels(
        [MODEL_DISPLAY_NAMES[mn] for mn in MODEL_NAMES],
        rotation=30,
        ha="right",
        fontsize=10,
    )
    ax.set_ylabel("mAP@0.5", fontsize=12)
    ax.set_title(
        "Cross-Model Comparison: mAP@0.5 (Final Epoch)", fontsize=14, fontweight="bold"
    )
    ax.set_ylim(0, max(mAPs) * 1.2 if max(mAPs) > 0 else 0.5)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, mAPs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "cross_model_map_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_cross_model_size_ap():
    """Grouped bar chart of AP_S / AP_M / AP_L across all models."""
    size_data = {"AP_S": [], "AP_M": [], "AP_L": []}
    for mn in MODEL_NAMES:
        history = load_metrics(mn)
        if history:
            size_data["AP_S"].append(
                history["val_AP_S"][-1] if history.get("val_AP_S") else 0.0
            )
            size_data["AP_M"].append(
                history["val_AP_M"][-1] if history.get("val_AP_M") else 0.0
            )
            size_data["AP_L"].append(
                history["val_AP_L"][-1] if history.get("val_AP_L") else 0.0
            )
        else:
            for k in size_data:
                size_data[k].append(0.0)

    x = np.arange(len(MODEL_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(
        x - width,
        size_data["AP_S"],
        width,
        label="AP_S (small)",
        color="#2A9D8F",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        x,
        size_data["AP_M"],
        width,
        label="AP_M (medium)",
        color="#E9C46A",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        x + width,
        size_data["AP_L"],
        width,
        label="AP_L (large)",
        color="#F4A261",
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_DISPLAY_NAMES[mn] for mn in MODEL_NAMES],
        rotation=30,
        ha="right",
        fontsize=10,
    )
    ax.set_ylabel("AP", fontsize=12)
    ax.set_title(
        "Cross-Model Comparison: COCO Size-Based AP (Final Epoch)",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "cross_model_size_ap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_cross_model_per_class_heatmap():
    """Heatmap of per-class AP across all 8 models."""
    # Build matrix: rows = classes, cols = models
    matrix = np.zeros((len(CLASSES), len(MODEL_NAMES)))
    for col, mn in enumerate(MODEL_NAMES):
        history = load_metrics(mn)
        if history and "val_per_class_AP" in history:
            last_per_class = history["val_per_class_AP"][-1]
            if last_per_class:
                for cls_idx_str, ap in last_per_class.items():
                    cls_idx = int(cls_idx_str)  # 1-indexed
                    row = cls_idx - 1  # map to 0-indexed matrix row
                    if 0 <= row < len(CLASSES):
                        matrix[row, col] = ap

    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = LinearSegmentedColormap.from_list(
        "RdYlGn", ["#E63946", "#F1FAEE", "#2A9D8F"]
    )
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels(
        [MODEL_DISPLAY_NAMES[mn] for mn in MODEL_NAMES],
        rotation=35,
        ha="right",
        fontsize=10,
    )
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES, fontsize=10)
    ax.set_title("Cross-Model Per-Class AP Comparison", fontsize=14, fontweight="bold")

    for i in range(len(CLASSES)):
        for j in range(len(MODEL_NAMES)):
            val = matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if val < 0.5 else "black",
            )

    fig.colorbar(im, ax=ax, label="Average Precision")
    fig.tight_layout()
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "cross_model_per_class_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_cross_model_training_time():
    """Compare total training time across all models."""
    times = []
    for mn in MODEL_NAMES:
        history = load_metrics(mn)
        if history and "total_time_s" in history:
            times.append(
                history["total_time_s"][-1] if history["total_time_s"] else 0.0
            )
        else:
            times.append(0.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [
        "#219EBC",
        "#FFB703",
        "#FB8500",
        "#D62828",
        "#8ECAE6",
        "#1D3557",
        "#264653",
        "#2A9D8F",
    ]
    bars = ax.bar(
        range(len(MODEL_NAMES)), times, color=colors, edgecolor="black", linewidth=0.5
    )
    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels(
        [MODEL_DISPLAY_NAMES[mn] for mn in MODEL_NAMES],
        rotation=30,
        ha="right",
        fontsize=10,
    )
    ax.set_ylabel("Total Training Time (seconds)", fontsize=12)
    ax.set_title(
        "Cross-Model Comparison: Total Training Time", fontsize=14, fontweight="bold"
    )
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.0f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "cross_model_training_time.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Visualize Faster R-CNN training results"
    )
    parser.add_argument(
        "--model", default=None, choices=MODEL_NAMES, help="Single model to visualize"
    )
    parser.add_argument(
        "--all", action="store_true", help="Generate cross-model comparison plots"
    )
    args = parser.parse_args()

    if args.all:
        print("Generating cross-model comparison plots...")
        plot_cross_model_map_comparison()
        plot_cross_model_size_ap()
        plot_cross_model_per_class_heatmap()
        plot_cross_model_training_time()
        print("\nAll cross-model plots saved to: results/")
    elif args.model:
        plot_per_model(args.model)
    else:
        print("Usage: python visualize_results.py --model model_00_baseline")
        print("   or: python visualize_results.py --all")


if __name__ == "__main__":
    main()
