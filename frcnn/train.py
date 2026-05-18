"""
Master training script for Faster R-CNN (ResNet50-FPN) on IDD Detection.

Usage:
    python train.py --model model_00_baseline
    python train.py --model model_00_baseline --resume   # resume from latest checkpoint

Output (per model folder):
    results/
        metrics.json          # per-epoch metrics
        metrics_history.pkl   # full training history
        training.log          # timestamped log
    checkpoints/
        checkpoint_epoch_XXX.pth

Requirements:
    1. Run `python analyze_dataset.py` first to produce dataset_analysis.pkl
       (required for all class_imbalance models: M3, M5, M6, M7)
    2. Install requirements: pip install -r requirements.txt
"""

import os
import sys
import json
import argparse
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Local imports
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
    LEARNING_RATE,
    MOMENTUM,
    WEIGHT_DECAY,
    NUM_EPOCHS,
    IMAGE_MIN_SIZE,
    IMAGE_MAX_SIZE,
)
import dataset as ds
import transforms as T
import losses as L
import utils as U

# ------------------------------------------------------------------
# Parse args
# ------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on IDD Detection")
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model config name (e.g. model_00_baseline)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint in the model folder",
    )
    parser.add_argument(
        "--dataset-root", default=DATASET_ROOT, help="Path to IDD_Detection/"
    )
    parser.add_argument(
        "--pkl-path",
        default="dataset_analysis.pkl",
        help="Path to dataset_analysis.pkl from analyze_dataset.py",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Number of epochs (default: {NUM_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size per GPU (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate (default: {LEARNING_RATE})",
    )
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    return parser.parse_args()


# ------------------------------------------------------------------
# Model builder
# ------------------------------------------------------------------


def build_model(num_classes: int, model_cfg: dict) -> torch.nn.Module:
    """Build Faster R-CNN with ResNet50-FPN backbone."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    weights = "DEFAULT"  # COCO pretrained
    model = fasterrcnn_resnet50_fpn(weights=weights, min_size=IMAGE_MIN_SIZE, max_size=IMAGE_MAX_SIZE)

    # Replace the box predictor for NUM_CLASSES (including background)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # RPN config — only override if small_bbox handling is enabled
    if model_cfg.get("small_bbox", False):
        # FPN has 5 levels (P2-P6); assign smaller anchors at fine levels
        anchor_generator = AnchorGenerator(
            sizes=((8,), (16,), (32,), (64,), (128,)),  # smaller than default
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
        model.rpn.anchor_generator = anchor_generator

    return model


# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------


def train_one_epoch(
    model, dataloader, optimizer, device, epoch: int, logger: U.Logger, model_cfg: dict
):
    """Run one training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Filter empty targets (can cause NaN loss)
        valid = [i for i, t in enumerate(targets) if len(t["boxes"]) > 0]
        if len(valid) == 0:
            continue
        images = [images[i] for i in valid]
        targets = [targets[i] for i in valid]

        try:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            total_loss += losses.item()
            num_batches += 1

            if batch_idx % 50 == 0:
                loss_str = ", ".join(
                    f"{k}={v.item():.4f}" for k, v in loss_dict.items()
                )
                logger.info(
                    f"  Epoch {epoch:02d} | Batch {batch_idx:04d} | Loss: {losses.item():.4f} | {loss_str}"
                )

        except Exception as e:
            logger.error(f"  Batch {batch_idx} failed: {e}")
            continue

    avg_loss = total_loss / max(num_batches, 1)
    logger.info(f"  Epoch {epoch:02d} average training loss: {avg_loss:.4f}")
    return avg_loss

def compute_val_loss(model, dataloader, device):
    """Compute validation loss by running model in train mode without gradients."""
    # Temporarily set to train mode to compute losses (Faster R-CNN only returns
    # loss_dict in training mode). Restored to train mode on exit so the training
    # loop can continue without disruption.
    model.train()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            valid = [i for i, t in enumerate(targets) if len(t["boxes"]) > 0]
            if len(valid) == 0:
                continue
            images = [images[i] for i in valid]
            targets = [targets[i] for i in valid]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            total_loss += losses.item()
            num_batches += 1

    # Restore to train mode (not eval) — caller is in the middle of training
    model.train()
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, device, logger: U.Logger) -> tuple:
    """Run evaluation on a dataloader. Returns (metrics_dict, eval_time_s)."""
    model.eval()
    logger.info("  Running evaluation...")
    eval_start = time.time()

    all_predictions = []
    all_ground_truths = []

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Run inference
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
            logger.info(f"    Eval batch {batch_idx + 1}/{len(dataloader)}")

    # Compute metrics
    metrics = U.compute_coco_ap(
        all_predictions,
        all_ground_truths,
        iou_threshold=0.5,
        class_names=CLASSES,
        compute_multi_iou=True,
    )

    eval_time = time.time() - eval_start

    logger.info(f"  mAP@0.5: {metrics['mAP@0.5']:.4f}")
    logger.info(
        f"  AP_S: {metrics['AP_S']:.4f}, AP_M: {metrics['AP_M']:.4f}, AP_L: {metrics['AP_L']:.4f}"
    )
    logger.info(f"  Per-class AP: {metrics['per_class_AP']}")
    logger.info(f"  Eval time: {eval_time:.1f}s")

    return metrics, eval_time


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    args = parse_args()
    model_name = args.model
    model_cfg = get_model_config(model_name)

    results_dir = get_results_dir(model_name)
    checkpoint_dir = get_checkpoint_dir(model_name)

    # Setup logger
    log_path = results_dir / "training.log"
    logger = U.Logger(str(log_path))
    logger.info("=" * 60)
    logger.info(f'Training: {model_cfg["name"]} ({model_name})')
    logger.info(
        f'Config: augmentation={model_cfg["augmentation"]}, '
        f'small_bbox={model_cfg["small_bbox"]}, '
        f'class_imbalance={model_cfg["class_imbalance"]}'
    )
    logger.info(f"Dataset root: {args.dataset_root}")
    logger.info(f"Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")
    logger.info(f"Results dir: {results_dir}")
    logger.info(f"Checkpoint dir: {checkpoint_dir}")
    logger.info("=" * 60)

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        if gpu_name:
            logger.info(f"Using GPU: {gpu_name}")
        else:
            logger.info(
                f"Using GPU (ROCm, device 0, {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)"
            )
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    # Check for class_imbalance dependency
    if model_cfg["class_imbalance"]:
        if not os.path.exists(args.pkl_path):
            logger.error(f"dataset_analysis.pkl not found at {args.pkl_path}")
            logger.error("Please run 'python analyze_dataset.py' first.")
            sys.exit(1)
        logger.info(f"Loaded class weights from: {args.pkl_path}")

    # Dataset
    transform = T.get_combined_transform(
        augmentation=model_cfg["augmentation"],
        small_bbox=model_cfg["small_bbox"],
    )

    logger.info("Loading train dataset...")
    train_ds = ds.IDDDataset(
        "train.txt", dataset_root=args.dataset_root, transform=transform
    )

    # Apply undersampling if class_imbalance is enabled
    if model_cfg["class_imbalance"]:
        logger.info("Applying class imbalance undersampling...")
        kept_entries = U.undersample_majority_classes(
            entries=train_ds.entries,
            dataset_root=args.dataset_root,
            pkl_path=args.pkl_path,
        )
        logger.info(
            f"Undersampled: {len(kept_entries)}/{len(train_ds.entries)} images kept"
        )
        train_ds.entries = kept_entries

    logger.info(f"Train dataset size: {len(train_ds)} images")

    logger.info("Loading val dataset...")
    val_ds = ds.IDDDataset(
        "val.txt",
        dataset_root=args.dataset_root,
        transform=ds.Compose([ds.ToTensor(), ds.Normalize()]),
    )
    logger.info(f"Val dataset size: {len(val_ds)} images")

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=False,
    )

    logger.info("Loading test dataset...")
    test_ds = ds.IDDDataset(
        "test.txt",
        dataset_root=args.dataset_root,
        transform=ds.Compose([ds.ToTensor(), ds.Normalize()]),
    )
    logger.info(f"Test dataset size: {len(test_ds)} images")

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda x: tuple(zip(*x)),
        pin_memory=False,
    )

    # Model
    logger.info("Building model (ResNet50-FPN)...")
    model = build_model(NUM_CLASSES + 1, model_cfg)  # +1 for background class (index 0)
    model.to(device)

    # Compile for NVIDIA CUDA only (not available/supported on ROCm)
    # if torch.cuda.is_available() and hasattr(torch, "compile"):
    #     logger.info("Compiling model with torch.compile() for ROCm...")
    #     model = torch.compile(model)

    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(
        params, lr=args.lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )

    # Resume support
    start_epoch = 1
    best_mAP = 0.0
    if args.resume:
        ep, best_mAP, ckpt_path = U.load_latest_checkpoint(
            checkpoint_dir, model, optimizer
        )
        if ep is not None:
            start_epoch = ep + 1
            logger.info(
                f"Resumed from epoch {ep}, best mAP={best_mAP:.4f}, checkpoint={ckpt_path}"
            )
        else:
            logger.info("No checkpoint found, starting from scratch")

    # Metrics tracker
    tracker = U.MetricsTracker(class_names=CLASSES)
    timer = U.Timer()

    # Training loop
    logger.info("Starting training loop...")
    for epoch in range(start_epoch, args.epochs + 1):
        timer.start_epoch()
        logger.info("-" * 50)
        logger.info(f"EPOCH {epoch}/{args.epochs}")

        # Train - time it separately
        train_start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, epoch, logger, model_cfg
        )
        train_time_s = time.time() - train_start

        total_time = timer.total_elapsed

        # Compute validation loss
        logger.info("  Computing validation loss...")
        val_loss = compute_val_loss(model, val_loader, device)

        # Evaluate on val set only (train-set eval removed — 54K images doubles epoch time)
        logger.info("  Evaluating on val set...")
        val_metrics, val_eval_time_s = evaluate(model, val_loader, device, logger)
        val_mAP = val_metrics["mAP@0.5"]

        logger.info(
            f"Epoch {epoch} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mAP@0.5={val_metrics['mAP@0.5']:.4f} | "
            f"val_mAP@0.5:0.95={val_metrics.get('mAP@0.5:0.95', 0):.4f} | "
            f"val_AP_S/M/L={val_metrics['AP_S']:.4f}/{val_metrics['AP_M']:.4f}/{val_metrics['AP_L']:.4f} | "
            f"val_eval={val_eval_time_s:.1f}s"
        )

        # Update tracker
        tracker.update(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_time_s=train_time_s,
            train_eval_time_s=0.0,
            val_eval_time_s=val_eval_time_s,
            train_metrics={},
            val_metrics=val_metrics,
            total_time_s=total_time,
        )

        # Save checkpoint (only best and last)
        is_best = val_mAP > best_mAP
        if is_best:
            best_mAP = val_mAP
            ckpt_path = U.save_checkpoint(
                model, optimizer, epoch, best_mAP, checkpoint_dir, val_metrics, name="checkpoint_best.pth"
            )
            logger.info(f"  Best checkpoint saved: {ckpt_path} (best_mAP={best_mAP:.4f})")
            
        if epoch == args.epochs:
            last_ckpt_path = U.save_checkpoint(
                model, optimizer, epoch, best_mAP, checkpoint_dir, val_metrics, name="checkpoint_last.pth"
            )
            logger.info(f"  Last checkpoint saved: {last_ckpt_path}")

        timer.end_epoch()

        # Per-epoch results save
        results_dir_epoch = results_dir / f"epoch_{epoch:03d}"
        results_dir_epoch.mkdir(exist_ok=True)
        tracker.to_json(str(results_dir_epoch / "metrics.json"))
        tracker.to_pickle(str(results_dir_epoch / "metrics_history.pkl"))

    # ----------------------------------------------------------------
    # Post-training plots: losses + val confusion matrix
    # ----------------------------------------------------------------
    logger.info("Generating training curves and val confusion matrix...")
    U.plot_training_curves(tracker.history, results_dir)

    # Val CM: use the epoch with best val mAP (most meaningful)
    best_epoch_idx = int(np.argmax(tracker.history['val_mAP@0.5']))
    val_cm = tracker.history['val_confusion_matrix'][best_epoch_idx]
    if val_cm is not None:
        best_ep_num = tracker.history['epoch'][best_epoch_idx]
        U.plot_confusion_matrix_12x12(
            matrix=val_cm,
            class_names=CLASSES,
            save_path=results_dir / 'confusion_matrix_val_normalized.png',
            title=f'Val Confusion Matrix — Best Epoch {best_ep_num} (12×12, normalized by true class)',
            normalize=True,
        )
        U.plot_confusion_matrix_12x12(
            matrix=val_cm,
            class_names=CLASSES,
            save_path=results_dir / 'confusion_matrix_val_counts.png',
            title=f'Val Confusion Matrix — Best Epoch {best_ep_num} (12×12, raw counts)',
            normalize=False,
        )
        np.save(results_dir / 'confusion_matrix_val.npy', np.array(val_cm))

    # ----------------------------------------------------------------
    # Final Evaluation on Test Set
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Evaluating on test set...")
    # Load best checkpoint for testing
    best_ckpt_path = checkpoint_dir / "checkpoint_best.pth"
    if best_ckpt_path.exists():
        logger.info(f"Loading best checkpoint for testing from: {best_ckpt_path}")
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    test_metrics, test_eval_time_s = evaluate(model, test_loader, device, logger)
    logger.info(f"  test_mAP@0.5: {test_metrics['mAP@0.5']:.4f}")
    logger.info(f"  test_eval_time: {test_eval_time_s:.1f}s")

    # Test CM plots
    test_cm = test_metrics.get('confusion_matrix')
    if test_cm is not None:
        U.plot_confusion_matrix_12x12(
            matrix=test_cm,
            class_names=CLASSES,
            save_path=results_dir / 'confusion_matrix_test_normalized.png',
            title='Test Confusion Matrix (12×12, normalized by true class)',
            normalize=True,
        )
        U.plot_confusion_matrix_12x12(
            matrix=test_cm,
            class_names=CLASSES,
            save_path=results_dir / 'confusion_matrix_test_counts.png',
            title='Test Confusion Matrix (12×12, raw counts)',
            normalize=False,
        )
        np.save(results_dir / 'confusion_matrix_test.npy', np.array(test_cm))

    tracker.history["test_metrics"] = test_metrics
    tracker.history["test_eval_time_s"] = test_eval_time_s
    tracker.to_json(str(results_dir / "final_tracker.json"))
    tracker.to_pickle(str(results_dir / "final_tracker_history.pkl"))

    # Final summary
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Best mAP: {best_mAP:.4f}")
    logger.info(f"Total time: {timer.total_elapsed:.1f}s")
    logger.info(f"Avg epoch time: {np.mean(timer.epoch_times) if timer.epoch_times else 0:.1f}s")
    logger.info(f"Total epochs: {len(timer.epoch_times)}")

    # Save final metrics
    # NOTE: tracker_history is intentionally excluded here because it contains
    # numpy arrays (confusion matrices) that are not JSON-serializable. The full
    # history is already persisted via tracker.to_json() and tracker.to_pickle()
    # above, so nothing is lost.
    final_metrics_path = results_dir / "final_metrics.json"
    final_metrics = {
        "best_mAP": best_mAP,
        "model_name": model_name,
        "model_cfg": model_cfg,
        "total_time_s": timer.total_elapsed,
        "avg_epoch_time_s": float(np.mean(timer.epoch_times)) if timer.epoch_times else 0.0,
        "epoch_times": timer.epoch_times,
        "timer_summary": timer.summary(),
    }
    with open(final_metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)

    logger.info(f"Final metrics saved to: {final_metrics_path}")
    logger.close()

    print(f"\nTraining complete for {model_name}")
    print(f"Best mAP: {best_mAP:.4f}")
    print(f"Results in: {results_dir}")


if __name__ == "__main__":
    main()
