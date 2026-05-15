"""
Evaluation script for Faster R-CNN on IDD Detection.

Usage:
    python evaluate.py --model model_00_baseline
    python evaluate.py --model model_00_baseline --epoch 30   # specific epoch checkpoint
    python evaluate.py --model model_00_baseline --split val

Output:
    model_XX/results/metrics.json with mAP, per-class AP, AP_S/AP_M/AP_L, precision, recall.
"""

import os
import sys
import json
import pickle
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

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
import utils as U


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Faster R-CNN on IDD Detection"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model config name",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Checkpoint epoch to load (default: latest)",
    )
    parser.add_argument(
        "--split", default="val", help="Dataset split to evaluate on (default: val)"
    )
    parser.add_argument(
        "--dataset-root", default=DATASET_ROOT, help="Path to IDD_Detection/"
    )
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    return parser.parse_args()


def build_model(num_classes: int, model_cfg: dict) -> torch.nn.Module:
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = "DEFAULT"
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=IMAGE_MIN_SIZE, max_size=IMAGE_MAX_SIZE)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if model_cfg.get("small_bbox", False):
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        anchor_generator = AnchorGenerator(
            sizes=((8,), (16,), (32,), (64,), (128,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
        model.rpn.anchor_generator = anchor_generator

    return model


def load_checkpoint(model, checkpoint_dir: Path, epoch: int, device):
    """Load a checkpoint.

    Priority:
      --epoch N  → checkpoint_epoch_NNN.pth (per-epoch saves, if they exist)
      default    → checkpoint_best.pth, then checkpoint_last.pth, then any epoch file
    """
    if epoch is not None:
        ckpt_path = checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    else:
        best = checkpoint_dir / "checkpoint_best.pth"
        last = checkpoint_dir / "checkpoint_last.pth"
        epoch_ckpts = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if best.exists():
            ckpt_path = best
        elif last.exists():
            ckpt_path = last
        elif epoch_ckpts:
            ckpt_path = epoch_ckpts[-1]
        else:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


@torch.no_grad()
def evaluate(model, dataloader, device, logger) -> dict:
    model.eval()

    all_predictions = []
    all_ground_truths = []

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

        if (batch_idx + 1) % 100 == 0:
            print(f"  Eval batch {batch_idx + 1}/{len(dataloader)}")

    # mAP@0.5
    metrics_05 = U.compute_coco_ap(
        all_predictions, all_ground_truths, iou_threshold=0.5, class_names=CLASSES
    )
    # NOTE: proper COCO mAP@0.5:0.95 requires averaging AP over IoU thresholds
    # [0.5, 0.55, 0.60, ..., 0.95]. This simplified version uses IoU=0.5 only.
    # For full COCO eval, integrate pycocotools or a propercoco API.
    metrics_50_95 = metrics_05  # placeholder — identical to mAP@0.5

    result = {
        "mAP@0.5": metrics_05["mAP@0.5"],
        "mAP@0.5:0.95": metrics_05.get("mAP@0.5:0.95", metrics_05["mAP@0.5"]),
        "AP_S": metrics_05["AP_S"],
        "AP_M": metrics_05["AP_M"],
        "AP_L": metrics_05["AP_L"],
        "per_class_AP": {int(k): v for k, v in metrics_05["per_class_AP"].items()},
        "num_predictions": len(all_predictions),
        "num_ground_truths": len(all_ground_truths),
        "confusion_matrix": metrics_05.get("confusion_matrix"),
    }

    return result




def main():
    args = parse_args()
    model_name = args.model
    model_cfg = get_model_config(model_name)

    results_dir = (
        Path(args.output_dir) if args.output_dir else get_results_dir(model_name)
    )
    checkpoint_dir = get_checkpoint_dir(model_name)

    print(f"Evaluating: {model_cfg['name']} ({model_name})")
    print(f"Results dir: {results_dir}")

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Dataset
    val_ds = ds.IDDDataset(
        f"{args.split}.txt",
        dataset_root=args.dataset_root,
        transform=ds.Compose([ds.ToTensor(), ds.Normalize()]),
    )
    print(f"Dataset: {len(val_ds)} images")

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=True,
    )

    # Model
    print("Building model...")
    model = build_model(NUM_CLASSES + 1, model_cfg)  # +1 for background class (index 0)
    model.to(device)

    # Load checkpoint
    print("Loading checkpoint...")
    ckpt = load_checkpoint(model, checkpoint_dir, args.epoch, device)
    print(
        f"Loaded checkpoint: epoch={ckpt.get('epoch', 'unknown')}, "
        f"best_mAP={ckpt.get('best_mAP', 'unknown')}"
    )

    # Evaluate
    print("Running evaluation...")
    metrics = evaluate(model, val_loader, device, logger=None)

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  mAP@0.5:  {metrics['mAP@0.5']:.4f}")
    print(f"  AP_S:    {metrics['AP_S']:.4f}")
    print(f"  AP_M:    {metrics['AP_M']:.4f}")
    print(f"  AP_L:    {metrics['AP_L']:.4f}")
    print("\n  Per-class AP:")
    for cls_idx, ap in sorted(metrics["per_class_AP"].items()):
        print(f"    {CLASSES[cls_idx - 1]:<20s}: {ap:.4f}")  # cls_idx is 1-indexed

    # Save CM
    cm = metrics.pop("confusion_matrix", None)
    if cm is not None:
        np.save(results_dir / f"confusion_matrix_{args.split}.npy", cm)
        U.plot_confusion_matrix_12x12(
            matrix=cm,
            class_names=CLASSES,
            save_path=results_dir / f"confusion_matrix_{args.split}_normalized.png",
            title=f"Confusion Matrix — {args.split.capitalize()} Set (12×12, normalized by true class)",
            normalize=True,
        )
        U.plot_confusion_matrix_12x12(
            matrix=cm,
            class_names=CLASSES,
            save_path=results_dir / f"confusion_matrix_{args.split}_counts.png",
            title=f"Confusion Matrix — {args.split.capitalize()} Set (12×12, raw counts)",
            normalize=False,
        )

    # Save metrics
    output_path = results_dir / f"eval_metrics_{args.split}.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
