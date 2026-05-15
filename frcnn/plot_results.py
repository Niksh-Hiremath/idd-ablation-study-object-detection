"""
Post-training results generator for Faster R-CNN on IDD Detection.

Loads saved artifacts from a completed training run and generates every
result output that train.py produces at the end.  Safe to re-run
multiple times; existing files are overwritten.

Usage:
    python plot_results.py --model model_00_baseline
    python plot_results.py --model model_00_baseline --no-eval   # skip re-evaluation, plots only

What it generates (all saved to <model>/results/):
    training_curves.png              — train/val loss + mAP + AP-by-size
    losses.json                      — all epoch-level numbers
    confusion_matrix_val_normalized.png   — 12×12 val CM (best epoch)
    confusion_matrix_val_counts.png
    confusion_matrix_val.npy
    confusion_matrix_test_normalized.png  — 12×12 test CM (best checkpoint)
    confusion_matrix_test_counts.png
    confusion_matrix_test.npy
    per_class_ap_bar.png
    timing_summary.json
    eval_summary.json                — mAP / timing for val + test
"""

import os
import sys
import json
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from torch.utils.data import DataLoader

import config
from config import (
    MODEL_CONFIGS, get_model_config, get_results_dir, get_checkpoint_dir,
    DATASET_ROOT, CLASSES, NUM_CLASSES, BATCH_SIZE, NUM_WORKERS,
    IMAGE_MIN_SIZE, IMAGE_MAX_SIZE,
)
import dataset as ds
import transforms as T
import utils as U


CLASS_SHORT = {
    "autorickshaw": "autorick.", "bicycle": "bicycle", "bus": "bus",
    "car": "car", "ego vehicle": "ego veh.", "motorcycle": "mcycle",
    "person": "person", "rider": "rider", "traffic light": "tl",
    "traffic sign": "tsign", "truck": "truck",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_tracker_history(results_dir: Path) -> dict:
    """Load MetricsTracker history from the latest available epoch pkl."""
    # Prefer final_tracker_history.pkl (written by new train.py at end of training)
    final_pkl = results_dir / "final_tracker_history.pkl"
    if final_pkl.exists():
        with open(final_pkl, "rb") as f:
            return pickle.load(f)

    # Fall back to latest epoch_N/metrics_history.pkl
    epoch_dirs = sorted(results_dir.glob("epoch_*"))
    for edir in reversed(epoch_dirs):
        pkl = edir / "metrics_history.pkl"
        if pkl.exists():
            with open(pkl, "rb") as f:
                return pickle.load(f)

    return {}


def load_val_cm(results_dir: Path, history: dict) -> np.ndarray | None:
    """Load val confusion matrix: npy file first, then tracker history."""
    npy = results_dir / "confusion_matrix_val.npy"
    if npy.exists():
        return np.load(npy)

    cms = history.get("val_confusion_matrix", [])
    maps = history.get("val_mAP@0.5", [])
    if not cms:
        return None
    # Use best-mAP epoch
    best_idx = int(np.argmax(maps)) if maps else len(cms) - 1
    cm = cms[best_idx]
    return np.array(cm) if cm is not None else None


def load_test_cm(results_dir: Path) -> np.ndarray | None:
    npy = results_dir / "confusion_matrix_test.npy"
    return np.load(npy) if npy.exists() else None


def load_eval_summary(results_dir: Path) -> dict:
    path = results_dir / "eval_summary.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Evaluation (re-run on best checkpoint)
# ---------------------------------------------------------------------------

def build_model(num_classes: int, model_cfg: dict):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    model = fasterrcnn_resnet50_fpn(
        weights="DEFAULT", min_size=IMAGE_MIN_SIZE, max_size=IMAGE_MAX_SIZE
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    if model_cfg.get("small_bbox", False):
        model.rpn.anchor_generator = __import__(
            "torchvision.models.detection.anchor_utils", fromlist=["AnchorGenerator"]
        ).AnchorGenerator(
            sizes=((8,), (16,), (32,), (64,), (128,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
    return model


@torch.no_grad()
def run_evaluation(model, dataloader, device, split_name: str) -> tuple[dict, float]:
    """Run model inference and compute full metrics. Returns (metrics, elapsed_s)."""
    model.eval()
    all_preds, all_gts = [], []
    t0 = time.perf_counter()
    for batch_idx, (images, targets) in enumerate(dataloader):
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            all_preds.append({
                "boxes":    out["boxes"].cpu(),
                "labels":   out["labels"].cpu(),
                "scores":   out["scores"].cpu(),
                "image_id": tgt["image_id"].cpu(),
            })
            all_gts.append({
                "boxes":    tgt["boxes"].cpu(),
                "labels":   tgt["labels"].cpu(),
                "image_id": tgt["image_id"].cpu(),
            })
        if (batch_idx + 1) % 100 == 0:
            print(f"    [{split_name}] batch {batch_idx+1}/{len(dataloader)}")
    elapsed = time.perf_counter() - t0
    metrics = U.compute_coco_ap(
        all_preds, all_gts, iou_threshold=0.5,
        class_names=CLASSES, compute_multi_iou=True,
    )
    return metrics, elapsed


def evaluate_splits(model_name: str, model_cfg: dict, checkpoint_dir: Path,
                    results_dir: Path, device) -> dict:
    """Load best checkpoint and evaluate val + test. Returns eval_summary dict."""
    print("\n[EVAL] Building model and loading best checkpoint...")
    model = build_model(NUM_CLASSES + 1, model_cfg)

    best_ckpt = checkpoint_dir / "checkpoint_best.pth"
    last_ckpt = checkpoint_dir / "checkpoint_last.pth"
    ckpt_path = best_ckpt if best_ckpt.exists() else last_ckpt
    if not ckpt_path.exists():
        # fallback: latest epoch checkpoint
        candidates = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if not candidates:
            print("[EVAL] No checkpoint found — skipping evaluation.")
            return {}
        ckpt_path = candidates[-1]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"[EVAL] Loaded: {ckpt_path.name}  (epoch {ckpt.get('epoch','?')})")

    plain_tf = T.get_plain_transform()
    eval_summary = {}

    for split in ["val", "test"]:
        txt_file = f"{split}.txt"
        split_ds = ds.IDDDataset(txt_file, dataset_root=DATASET_ROOT, transform=plain_tf)
        loader = DataLoader(
            split_ds, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, collate_fn=lambda x: tuple(zip(*x)), pin_memory=False,
        )
        print(f"\n[EVAL] {split.upper()} set — {len(split_ds)} images")
        metrics, elapsed = run_evaluation(model, loader, device, split)

        cm = metrics.get("confusion_matrix")
        if cm is not None:
            np.save(results_dir / f"confusion_matrix_{split}.npy", cm)
            U.plot_confusion_matrix_12x12(
                matrix=cm, class_names=CLASSES,
                save_path=results_dir / f"confusion_matrix_{split}_normalized.png",
                title=f"{split.capitalize()} Confusion Matrix (12×12, normalized by true class)",
                normalize=True,
            )
            U.plot_confusion_matrix_12x12(
                matrix=cm, class_names=CLASSES,
                save_path=results_dir / f"confusion_matrix_{split}_counts.png",
                title=f"{split.capitalize()} Confusion Matrix (12×12, raw counts)",
                normalize=False,
            )

        eval_summary[split] = {
            "time_seconds":  round(elapsed, 2),
            "mAP50":         round(float(metrics["mAP@0.5"]), 4),
            "mAP50_95":      round(float(metrics.get("mAP@0.5:0.95", 0)), 4),
            "AP_S":          round(float(metrics["AP_S"]), 4),
            "AP_M":          round(float(metrics["AP_M"]), 4),
            "AP_L":          round(float(metrics["AP_L"]), 4),
            "per_class_AP50": {
                CLASSES[int(k) - 1]: round(float(v), 4)
                for k, v in metrics["per_class_AP"].items()
                if 1 <= int(k) <= len(CLASSES)
            },
            "cm_shape": list(cm.shape) if cm is not None else None,
        }
        print(f"  mAP@0.5={eval_summary[split]['mAP50']:.4f}  "
              f"mAP@0.5:0.95={eval_summary[split]['mAP50_95']:.4f}  "
              f"time={elapsed:.1f}s")

    with open(results_dir / "eval_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"\n[EVAL] Saved eval_summary.json")
    return eval_summary


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_training_curves(history: dict, results_dir: Path):
    """Train/val loss + mAP + AP-by-size in a single figure."""
    epochs = history.get("epoch", [])
    if not epochs:
        print("  [SKIP] No epoch history found.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Faster R-CNN — Training Curves", fontsize=14)

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="train loss", linewidth=1.8, color="#E63946")
    ax.plot(epochs, history["val_loss"],   label="val loss",   linewidth=1.8, color="#457B9D", linestyle="--")
    ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # mAP
    ax = axes[1]
    ax.plot(epochs, history["val_mAP@0.5"],      label="val mAP@0.5",      linewidth=1.8, color="#2A9D8F")
    ax.plot(epochs, history["val_mAP@0.5:0.95"], label="val mAP@0.5:0.95", linewidth=1.8, color="#E9C46A", linestyle="--")
    best_ep_idx = int(np.argmax(history["val_mAP@0.5"]))
    ax.axvline(epochs[best_ep_idx], color="green", linestyle=":", alpha=0.7,
               label=f"best ep {epochs[best_ep_idx]}")
    ax.set_title("mAP"); ax.set_xlabel("Epoch"); ax.set_ylabel("mAP")
    ax.set_ylim(0, 1); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # AP by size
    ax = axes[2]
    ax.plot(epochs, history["val_AP_S"], label="AP_S (small)",  linewidth=1.8, color="#264653")
    ax.plot(epochs, history["val_AP_M"], label="AP_M (medium)", linewidth=1.8, color="#2A9D8F")
    ax.plot(epochs, history["val_AP_L"], label="AP_L (large)",  linewidth=1.8, color="#E9C46A")
    ax.set_title("AP by Object Size"); ax.set_xlabel("Epoch"); ax.set_ylabel("AP")
    ax.set_ylim(0, 1); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = results_dir / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] training_curves.png")

    # Save losses.json
    def _py(v):
        if hasattr(v, "item"):   return v.item()
        if hasattr(v, "tolist"): return v.tolist()
        if isinstance(v, list):  return [_py(x) for x in v]
        return v

    loss_data = {k: _py(history[k]) for k in [
        "epoch", "train_loss", "val_loss",
        "val_mAP@0.5", "val_mAP@0.5:0.95",
        "val_AP_S", "val_AP_M", "val_AP_L",
        "val_eval_time_s", "train_time_s",
    ] if k in history}
    with open(results_dir / "losses.json", "w") as f:
        json.dump(loss_data, f, indent=2)
    print(f"  [OK] losses.json")


def plot_per_class_ap_bar(history: dict, results_dir: Path):
    """Bar chart of per-class AP from the best epoch."""
    val_pc = history.get("val_per_class_AP", [])
    mAPs   = history.get("val_mAP@0.5", [])
    if not val_pc or not mAPs:
        print("  [SKIP] per_class_ap_bar — no data")
        return

    best_idx = int(np.argmax(mAPs))
    per_class = val_pc[best_idx]  # dict: cls_idx (int) -> AP
    if not per_class:
        print("  [SKIP] per_class_ap_bar — empty")
        return

    sorted_items = sorted(per_class.items(), key=lambda x: int(x[0]))
    cls_indices  = [int(k) for k, _ in sorted_items]
    ap_values    = [float(v) for _, v in sorted_items]
    cls_short    = [CLASS_SHORT.get(CLASSES[i - 1], CLASSES[i - 1]) for i in cls_indices]

    colors = ["#2A9D8F" if ap >= 0.7 else "#E9C46A" if ap >= 0.4 else "#E63946"
              for ap in ap_values]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(cls_short)), ap_values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(cls_short)))
    ax.set_xticklabels(cls_short, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("AP@0.5", fontsize=12)
    ax.set_title(f"Per-Class AP — Best Epoch {history['epoch'][best_idx]}", fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    for bar, ap in zip(bars, ap_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{ap:.2f}", ha="center", va="bottom", fontsize=8)
    ax.legend(handles=[
        mpatches.Patch(color="#2A9D8F", label="≥0.7 (good)"),
        mpatches.Patch(color="#E9C46A", label="0.4–0.7 (moderate)"),
        mpatches.Patch(color="#E63946", label="<0.4 (poor)"),
    ], loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(results_dir / "per_class_ap_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] per_class_ap_bar.png")


def plot_timing_summary(history: dict, eval_summary: dict, results_dir: Path):
    """Save a timing_summary.json and a timing bar chart."""
    epochs         = history.get("epoch", [])
    train_times    = history.get("train_time_s", [])
    val_eval_times = history.get("val_eval_time_s", [])

    timing = {
        "epochs":              epochs,
        "train_time_s":        [round(float(t), 1) for t in train_times],
        "val_eval_time_s":     [round(float(t), 1) for t in val_eval_times],
        "avg_train_time_s":    round(float(np.mean(train_times)), 1)    if train_times    else None,
        "avg_val_eval_time_s": round(float(np.mean(val_eval_times)), 1) if val_eval_times else None,
        "total_train_time_s":  round(float(np.sum(train_times)), 1)     if train_times    else None,
    }
    if eval_summary:
        timing["val_inference_time_s"]  = eval_summary.get("val",  {}).get("time_seconds")
        timing["test_inference_time_s"] = eval_summary.get("test", {}).get("time_seconds")

    with open(results_dir / "timing_summary.json", "w") as f:
        json.dump(timing, f, indent=2)
    print(f"  [OK] timing_summary.json")

    if not epochs:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.35
    x = np.arange(len(epochs))
    ax.bar(x - w/2, [t/60 for t in train_times],    w, label="Train time (min)",    color="#E63946", alpha=0.85)
    ax.bar(x + w/2, [t/60 for t in val_eval_times], w, label="Val eval time (min)", color="#457B9D", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(epochs)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Minutes")
    ax.set_title("Per-Epoch Timing")
    ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "timing_per_epoch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] timing_per_epoch.png")


def print_final_summary(history: dict, eval_summary: dict, model_name: str):
    epochs = history.get("epoch", [])
    mAPs   = history.get("val_mAP@0.5", [])
    best   = int(np.argmax(mAPs)) if mAPs else -1

    print("\n" + "=" * 60)
    print(f"  RESULTS SUMMARY — {model_name}")
    print("=" * 60)
    if best >= 0:
        print(f"  Best epoch:      {epochs[best]}")
        print(f"  Val mAP@0.5:     {mAPs[best]:.4f}")
        print(f"  Val mAP@0.5:0.95: {history['val_mAP@0.5:0.95'][best]:.4f}")
        print(f"  Val AP_S/M/L:    {history['val_AP_S'][best]:.4f} / "
              f"{history['val_AP_M'][best]:.4f} / {history['val_AP_L'][best]:.4f}")
    for split, info in eval_summary.items():
        if "error" in info:
            print(f"  {split} eval: ERROR — {info['error']}")
        else:
            print(f"  {split} mAP@0.5={info['mAP50']:.4f}  "
                  f"mAP@0.5:0.95={info['mAP50_95']:.4f}  "
                  f"time={info['time_seconds']:.1f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Post-training results generator for FRCNN")
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()),
                        help="Model name (e.g. model_00_baseline)")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip re-evaluation; use existing .npy files for CMs")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    model_name = args.model
    model_cfg  = get_model_config(model_name)
    results_dir = get_results_dir(model_name)
    checkpoint_dir = get_checkpoint_dir(model_name)

    print(f"\n{'='*60}")
    print(f"  POST-TRAINING RESULTS: {model_name}")
    print(f"  Results dir: {results_dir}")
    print(f"{'='*60}")

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  Device: GPU ({torch.cuda.get_device_name(0) or 'ROCm'})")
    else:
        device = torch.device("cpu")
        print("  Device: CPU")

    # 1. Load training history
    print("\n[1/4] Loading training history...")
    history = load_tracker_history(results_dir)
    if not history:
        print("  WARNING: No tracker history found.")
    else:
        print(f"  Epochs available: {len(history.get('epoch', []))}")

    # 2. Generate training curves and losses.json
    print("\n[2/4] Plotting training curves...")
    plot_training_curves(history, results_dir)
    plot_per_class_ap_bar(history, results_dir)

    # 3. Evaluation (re-run or load from saved .npy)
    eval_summary = load_eval_summary(results_dir)
    val_cm_exists  = (results_dir / "confusion_matrix_val.npy").exists()
    test_cm_exists = (results_dir / "confusion_matrix_test.npy").exists()

    if args.no_eval:
        print("\n[3/4] Skipping re-evaluation (--no-eval). Loading saved CMs...")
    elif val_cm_exists and test_cm_exists and eval_summary:
        print("\n[3/4] Saved CMs and eval_summary found — skipping re-evaluation.")
        print("      (Pass no --no-eval to force re-evaluation)")
    else:
        print("\n[3/4] Running val + test evaluation with best checkpoint...")
        eval_summary = evaluate_splits(model_name, model_cfg, checkpoint_dir, results_dir, device)

    # 4. Plot confusion matrices (from npy files)
    print("\n[4/4] Plotting confusion matrices...")
    val_cm = load_val_cm(results_dir, history)
    if val_cm is not None:
        assert val_cm.shape == (NUM_CLASSES + 1, NUM_CLASSES + 1), \
            f"Expected ({NUM_CLASSES+1},{NUM_CLASSES+1}), got {val_cm.shape}"
        np.save(results_dir / "confusion_matrix_val.npy", val_cm)
        U.plot_confusion_matrix_12x12(
            val_cm, CLASSES, results_dir / "confusion_matrix_val_normalized.png",
            "Val Confusion Matrix (12×12, normalized by true class)", normalize=True)
        U.plot_confusion_matrix_12x12(
            val_cm, CLASSES, results_dir / "confusion_matrix_val_counts.png",
            "Val Confusion Matrix (12×12, raw counts)", normalize=False)
    else:
        print("  [SKIP] Val CM not available.")

    test_cm = load_test_cm(results_dir)
    if test_cm is not None:
        assert test_cm.shape == (NUM_CLASSES + 1, NUM_CLASSES + 1), \
            f"Expected ({NUM_CLASSES+1},{NUM_CLASSES+1}), got {test_cm.shape}"
        U.plot_confusion_matrix_12x12(
            test_cm, CLASSES, results_dir / "confusion_matrix_test_normalized.png",
            "Test Confusion Matrix (12×12, normalized by true class)", normalize=True)
        U.plot_confusion_matrix_12x12(
            test_cm, CLASSES, results_dir / "confusion_matrix_test_counts.png",
            "Test Confusion Matrix (12×12, raw counts)", normalize=False)
    else:
        print("  [SKIP] Test CM not available (run without --no-eval to generate).")

    # 5. Timing summary
    plot_timing_summary(history, eval_summary, results_dir)

    # 6. Final printout
    print_final_summary(history, eval_summary, model_name)

    print(f"\nAll results saved to: {results_dir}/")


if __name__ == "__main__":
    main()
