"""
Standalone script to compute full evaluation metrics on a trained checkpoint.

This does NOT retrain — it loads an existing checkpoint and evaluates it on
the train and/or val splits, computing all metrics including mAP@0.5:0.95,
per-class AP, and confusion matrices.

Usage:
    python new_metrics.py --model model_00_baseline --checkpoint path/to/checkpoint.pth
    python new_metrics.py --model model_00_baseline  # auto-finds latest checkpoint
    python new_metrics.py --model model_00_baseline --split val  # val only (default: both)
    python new_metrics.py --model model_00_baseline --split train
    python new_metrics.py --model model_00_baseline --split both

Outputs (saved to {model_name}/results/):
    new_metrics_{split}_{epoch}.json   # human-readable, confusion matrix as nested lists
    new_metrics_{split}_{epoch}.pkl    # raw numpy arrays preserved
"""

import os
import sys
import json
import pickle
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Import from train.py (guarded) and utils.py
import config
from config import (
    MODEL_CONFIGS,
    get_model_config,
    get_results_dir,
    get_checkpoint_dir,
    DATASET_ROOT,
    CLASSES,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
    IMAGE_MIN_SIZE,
    IMAGE_MAX_SIZE,
)
import dataset as ds
import transforms as T
import utils as U


# ------------------------------------------------------------------
# Parse args
# ------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute full evaluation metrics on a trained checkpoint"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model config name (e.g. model_00_baseline)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint .pth file (default: auto-find latest)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="both",
        choices=["train", "val", "test", "both"],
        help="Which split(s) to evaluate (default: both = train + val). Use 'test' for final test-set eval.",
    )
    parser.add_argument(
        "--dataset-root",
        default=DATASET_ROOT,
        help="Path to IDD_Detection/ (default: from config)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size for evaluation (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use: cuda or cpu (default: cuda)",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Model builder (reused from train.py)
# ------------------------------------------------------------------


def build_model(num_classes: int, model_cfg: dict) -> torch.nn.Module:
    """Build Faster R-CNN with ResNet50-FPN backbone."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    weights = "DEFAULT"
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=IMAGE_MIN_SIZE, max_size=IMAGE_MAX_SIZE)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if model_cfg.get("small_bbox", False):
        anchor_generator = AnchorGenerator(
            sizes=((8,), (16,), (32,), (64,), (128,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
        model.rpn.anchor_generator = anchor_generator

    return model


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------


@torch.no_grad()
def evaluate_split(model, dataloader, device) -> tuple:
    """Evaluate on a dataloader. Returns (metrics_dict, eval_time_s)."""
    model.eval()

    all_predictions = []
    all_ground_truths = []

    eval_start = time.time()

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            all_predictions.append(
                {
                    "boxes": out["boxes"].cpu(),
                    "labels": out["labels"].cpu(),
                    "scores": out["scores"].cpu(),
                    "image_id": tgt["image_id"].cpu(),
                }
            )
            all_ground_truths.append(
                {
                    "boxes": tgt["boxes"].cpu(),
                    "labels": tgt["labels"].cpu(),
                    "image_id": tgt["image_id"].cpu(),
                }
            )

    eval_time = time.time() - eval_start

    # Compute full metrics
    metrics = U.compute_coco_ap(
        all_predictions,
        all_ground_truths,
        iou_threshold=0.5,
        class_names=CLASSES,
        compute_multi_iou=True,
    )

    return metrics, eval_time


# ------------------------------------------------------------------
# Pretty printing
# ------------------------------------------------------------------


def print_metrics_summary(metrics: dict, split_name: str, eval_time: float):
    """Print a clearly formatted summary to stdout."""
    print(f"\n{'=' * 60}")
    print(f"  {split_name.upper()} SET METRICS  (eval time: {eval_time:.1f}s)")
    print(f"{'=' * 60}")

    print(f"  mAP@0.5:      {metrics['mAP@0.5']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics.get('mAP@0.5:0.95', 0):.4f}")
    print(f"  AP Small:    {metrics['AP_S']:.4f}")
    print(f"  AP Medium:   {metrics['AP_M']:.4f}")
    print(f"  AP Large:    {metrics['AP_L']:.4f}")

    print(f"\n  Per-class AP:")
    print(f"  {'Class':<20} {'AP':>8}  {'Rank':>6}")
    print(f"  {'-' * 38}")

    per_class = metrics.get("per_class_AP", {})
    sorted_classes = sorted(per_class.items(), key=lambda x: x[1], reverse=True)
    for rank, (cls_idx, ap_val) in enumerate(sorted_classes, 1):
        # per_class_AP keys are 1-indexed (1..11); CLASSES is 0-indexed (0..10).
        # Subtract 1 to convert: cls_idx=1 → CLASSES[0]="autorickshaw", etc.
        zero_idx = int(cls_idx) - 1
        cls_name = CLASSES[zero_idx] if 0 <= zero_idx < len(CLASSES) else f"class_{cls_idx}"
        print(f"  {cls_name:<20} {ap_val:>8.4f}  {rank:>6}")

    print(f"\n  Confusion Matrix ({len(CLASSES) + 1} x {len(CLASSES) + 1}):")
    cm = metrics.get("confusion_matrix")
    if cm is not None:
        # Build labels: class names + "unmatched"
        col_labels = list(CLASSES) + ["unmatched"]
        # Truncate col labels if needed for terminal width
        max_label_len = 12
        col_labels_display = [
            (l[: max_label_len - 2] + ".." if len(l) > max_label_len else l)
            for l in col_labels
        ]

        # Print header
        header = "GT\\PD".ljust(max_label_len) + "".join(
            f" {l:>{max_label_len}}" for l in col_labels_display
        )
        print(f"  {header}")
        print(f"  {'-' * len(header)}")

        # Print rows
        for row_idx, row in enumerate(cm):
            row_label = col_labels_display[row_idx] if row_idx < len(col_labels_display) else str(row_idx)
            row_str = f"  {row_label:>{max_label_len}}"
            for val in row:
                val_str = str(int(val))
                if len(val_str) > max_label_len - 1:
                    val_str = val_str[: max_label_len - 3] + ".."
                row_str += f" {val_str:>{max_label_len}}"
            print(row_str)


def save_results(model_name: str, split: str, epoch: int, metrics: dict, eval_time: float):
    """Save metrics to JSON and pickle files."""
    results_dir = get_results_dir(model_name)

    # JSON: human-readable, confusion matrix as nested lists
    json_path = results_dir / f"new_metrics_{split}_{epoch:03d}.json"
    serializable = {
        "model": model_name,
        "split": split,
        "epoch": epoch,
        "eval_time_s": eval_time,
        "mAP@0.5": metrics["mAP@0.5"],
        "mAP@0.5:0.95": metrics.get("mAP@0.5:0.95", 0),
        "AP_S": metrics["AP_S"],
        "AP_M": metrics["AP_M"],
        "AP_L": metrics["AP_L"],
        "per_class_AP": {
            str(cls_idx): ap_val for cls_idx, ap_val in metrics["per_class_AP"].items()
        },
        # Note: train_time_s cannot be derived from a checkpoint alone
        # (the old metrics_history.pkl stored epoch_time_s which included eval time)
        "train_time_s": None,  # not available from checkpoint
        "confusion_matrix": (
            metrics["confusion_matrix"].tolist()
            if metrics.get("confusion_matrix") is not None
            else None
        ),
    }
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"  Saved JSON: {json_path}")

    # Pickle: raw numpy arrays preserved
    pkl_path = results_dir / f"new_metrics_{split}_{epoch:03d}.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(metrics, f)
    print(f"  Saved PKL:  {pkl_path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    args = parse_args()
    model_name = args.model
    model_cfg = get_model_config(model_name)

    results_dir = get_results_dir(model_name)
    checkpoint_dir = get_checkpoint_dir(model_name)

    # Load checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            print(f"Error: checkpoint not found at {ckpt_path}")
            sys.exit(1)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        epoch = ckpt.get("epoch", 0)
        print(f"Loaded checkpoint from: {ckpt_path}")
    else:
        # Auto-find latest checkpoint
        checkpoints = sorted(Path(checkpoint_dir).glob("checkpoint_epoch_*.pth"))
        if not checkpoints:
            print(f"Error: No checkpoint found in {checkpoint_dir}")
            sys.exit(1)
        ckpt_path = checkpoints[-1]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        epoch = ckpt.get("epoch", 0)
        print(f"Auto-found checkpoint: {ckpt_path}")

    print(f"\nModel: {model_cfg['name']}")
    print(f"Epoch: {epoch}")

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"Device: CPU")

    # Build model
    print("Building model...")
    model = build_model(NUM_CLASSES + 1, model_cfg)  # +1 for background class (index 0)
    model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Plain transform (no augmentation — evaluation always uses clean images)
    plain_transform = T.get_plain_transform()

    # Determine which splits to evaluate
    splits_to_eval = []
    if args.split in ("train", "both"):
        splits_to_eval.append("train")
    if args.split in ("val", "both"):
        splits_to_eval.append("val")
    if args.split == "test":
        splits_to_eval.append("test")

    for split in splits_to_eval:
        print(f"\n{'=' * 60}")
        print(f"  Evaluating on {split.upper()} split...")
        print(f"{'=' * 60}")

        dataset = ds.IDDDataset(
            f"{split}.txt",
            dataset_root=args.dataset_root,
            transform=plain_transform,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=lambda x: tuple(zip(*x)),
            pin_memory=False,
        )
        print(f"  Dataset size: {len(dataset)} images")

        metrics, eval_time = evaluate_split(model, dataloader, device)

        print_metrics_summary(metrics, split, eval_time)
        save_results(model_name, split, epoch, metrics, eval_time)

    print(f"\nDone. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
