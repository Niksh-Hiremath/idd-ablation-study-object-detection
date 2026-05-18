"""
YOLOv11s Small Object Sensitivity Training on IDD_95kDetection
==============================================================
Small object technique vs baseline (ZERO augmentation in both models):
  imgsz=1280  — 4× more pixels per small object vs baseline 640
               DOTA dataset: AP_S jumps from ~42% at 640px to 64% at 1024px.
               This is the ONLY variable changed vs baseline (clean ablation).

  multi_scale — DISABLED (ROCm JIT compiles new kernels per unique shape,
               taking minutes each; fixed imgsz=1280 compiles once).

ALL augmentation explicitly disabled (every Ultralytics param zeroed):
  hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0,
  shear=0, perspective=0, flipud=0, fliplr=0, mosaic=0, mixup=0,
  copy_paste=0, erasing=0, augment=False

Every epoch checkpoint saved (save_period=1) so training can be stopped
when mAP saturates. Monitor with: tail -f <run_dir>/results.csv

AP_S / AP_M / AP_L use COCO area thresholds applied to the IDD dataset:
  Small  : box area < 32² = 1024 px²
  Medium : 1024 ≤ area < 96² = 9216 px²
  Large  : area ≥ 9216 px²

Research basis:
  • imgsz=1280: DOTA aerial dataset shows YOLOv11 AP_S 64.3% at 1024px vs ~42% at 640px
  • PPM-YOLOv11: +9.3% mAP on VisDrone (dense small-object dataset) with P2 head + higher res
  • multi_scale: random resize makes model scale-invariant, well-established for small objects

Usage:
  # First-time setup (creates symlinks + image lists + dataset.yaml):
  python yolov11s_small_object.py --setup

  # Train small-object model:
  python yolov11s_small_object.py

  # Train and compare against an existing baseline checkpoint:
  python yolov11s_small_object.py --baseline-weights runs/yolov11s_baseline/.../best.pt
"""

import os
import sys
import json
import time
import argparse

# Disable MIOpen exhaustive kernel search (ROCm equivalent of cudnn.benchmark).
# Without this, MIOpen autotunes every conv kernel on first run — taking 30-60
# minutes before epoch 1 starts. FAST mode picks the first valid kernel immediately.
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
os.environ.setdefault('MIOPEN_FIND_ENFORCE', 'NONE')
from collections import defaultdict
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

CLASS_NAMES = [
    'autorickshaw', 'bicycle', 'bus', 'car', 'ego vehicle',
    'motorcycle', 'person', 'rider', 'traffic light', 'traffic sign', 'truck',
]
NC = len(CLASS_NAMES)

COCO_SMALL  = 32 ** 2   # 1024 px²
COCO_MEDIUM = 96 ** 2   # 9216 px²

DATASET_ROOT = Path('/workspace/mlpr/IDD_95kDetection')


# ──────────────────────────────────────────────────────────────────────────────
# Dataset setup
# ──────────────────────────────────────────────────────────────────────────────

def setup_dataset(data_root: Path) -> str:
    """Create label symlinks, write image-list txt files, write dataset.yaml.
    Returns absolute path to dataset.yaml.
    """
    data_root = Path(data_root)
    for split_file in ['train_yolo.txt', 'val_yolo.txt', 'test_yolo.txt']:
        src = data_root / split_file
        if not src.exists():
            print(f"  [SKIP] {split_file} not found")
            continue

        with open(src) as f:
            lines = [l.strip() for l in f if l.strip()]

        img_paths = []
        symlinked, skipped = 0, 0
        for line in lines:
            parts = line.split(',')
            img_rel = parts[0].strip()
            img_abs = data_root / img_rel
            img_paths.append(str(img_abs))

            if len(parts) == 2:
                lbl_rel = parts[1].strip().replace('\\', '/')
                lbl_src = data_root / lbl_rel
                lbl_dst = img_abs.with_suffix('.txt')
                if lbl_src.exists() and not lbl_dst.exists():
                    try:
                        lbl_dst.symlink_to(lbl_src)
                        symlinked += 1
                    except OSError:
                        skipped += 1
                elif lbl_dst.exists():
                    skipped += 1

        out_txt = data_root / split_file.replace('_yolo.txt', '_images.txt')
        out_txt.write_text('\n'.join(img_paths) + '\n')
        print(f"  {split_file}: {len(img_paths)} images, {symlinked} symlinks created → {out_txt.name}")

    yaml_path = data_root / 'dataset.yaml'
    cfg = {
        'path':  str(data_root),
        'train': 'train_images.txt',
        'val':   'val_images.txt',
        'test':  'test_images.txt',
        'names': {i: n for i, n in enumerate(CLASS_NAMES)},
        'nc':    NC,
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(cfg, f, sort_keys=False)
    print(f"  Wrote dataset.yaml → {yaml_path}")
    return str(yaml_path)


# ──────────────────────────────────────────────────────────────────────────────
# AP_S / AP_M / AP_L computation
# ──────────────────────────────────────────────────────────────────────────────

def _box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    """IoU of two xyxy boxes."""
    ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / (union + 1e-9)


def _compute_ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """AP@0.5 via 101-point COCO interpolation."""
    if n_gt == 0 or len(conf) == 0:
        return 0.0
    order = np.argsort(-conf)
    tp = tp[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1 - tp)
    rec = tp_cum / n_gt
    pre = tp_cum / (tp_cum + fp_cum + 1e-9)
    mrec = np.concatenate(([0.0], rec,  [1.0]))
    mpre = np.concatenate(([1.0], pre,  [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(x, mrec, mpre)))   # standard COCO 101-point mean


def _collect_detections(model, img_paths: list, eval_imgsz: int,
                        iou_thresh: float = 0.5, batch_size: int = 16):
    """
    Run inference on img_paths and match predictions to GT.

    Returns:
      detections:        cls_idx → list of (conf, is_tp:bool, gt_area_or_None)
      gt_areas_by_cls:   cls_idx → list of all GT box areas (px²)
    """
    detections      = defaultdict(list)
    gt_areas_by_cls = defaultdict(list)

    total = len(img_paths)
    for start in range(0, total, batch_size):
        batch = img_paths[start:start + batch_size]
        if (start // batch_size) % 20 == 0:
            print(f"    [{start}/{total}] running inference...")

        results = model.predict(batch, verbose=False, imgsz=eval_imgsz)

        for result, img_path in zip(results, batch):
            ih, iw = result.orig_shape  # (H, W)

            # ── Ground truth ──────────────────────────────────────────────
            lbl_path = Path(img_path).with_suffix('.txt')
            gt_boxes = []  # [cls, xyxy_px, area_px², matched]
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    c  = int(parts[0])
                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    x1 = (cx - w / 2) * iw;  y1 = (cy - h / 2) * ih
                    x2 = (cx + w / 2) * iw;  y2 = (cy + h / 2) * ih
                    area = max(0.0, (x2 - x1) * (y2 - y1))
                    gt_boxes.append([c, np.array([x1, y1, x2, y2]), area, False])
                    gt_areas_by_cls[c].append(area)

            # ── Predictions ───────────────────────────────────────────────
            if result.boxes is None or len(result.boxes) == 0:
                continue

            pred_xyxy = result.boxes.xyxy.cpu().numpy()
            pred_conf = result.boxes.conf.cpu().numpy()
            pred_cls  = result.boxes.cls.cpu().numpy().astype(int)

            # Greedy matching: highest-confidence first
            order = np.argsort(-pred_conf)
            for idx in order:
                pb    = pred_xyxy[idx]
                pc    = int(pred_cls[idx])
                pconf = float(pred_conf[idx])

                best_iou = iou_thresh
                best_gi  = -1
                for gi, (gc, gb, ga, used) in enumerate(gt_boxes):
                    if gc != pc or used:
                        continue
                    iou_v = _box_iou(pb, gb)
                    if iou_v > best_iou:
                        best_iou = iou_v
                        best_gi  = gi

                if best_gi >= 0:
                    gt_boxes[best_gi][3] = True
                    detections[pc].append((pconf, True, gt_boxes[best_gi][2]))
                else:
                    detections[pc].append((pconf, False, None))

    return detections, gt_areas_by_cls


def compute_size_stratified_ap(model, images_file: str, eval_imgsz: int,
                                iou_thresh: float = 0.5) -> dict:
    """
    Compute mAP@0.5 and AP_S / AP_M / AP_L over the image list.
    Area bins (COCO): S < 1024 px², M 1024-9216 px², L ≥ 9216 px².
    """
    img_paths = [l.strip() for l in Path(images_file).read_text().splitlines() if l.strip()]
    print(f"\n  Size-stratified AP on {len(img_paths)} images (imgsz={eval_imgsz})...")

    t0 = time.perf_counter()
    detections, gt_areas_by_cls = _collect_detections(model, img_paths, eval_imgsz, iou_thresh)
    elapsed = time.perf_counter() - t0
    print(f"    Inference + matching done in {elapsed:.0f}s")

    BINS = {
        'mAP@0.5': (0,           float('inf')),
        'AP_S':    (0,           COCO_SMALL),
        'AP_M':    (COCO_SMALL,  COCO_MEDIUM),
        'AP_L':    (COCO_MEDIUM, float('inf')),
    }

    results = {}
    for bin_name, (min_a, max_a) in BINS.items():
        per_class_ap = []
        for cls_idx in range(NC):
            all_gt_areas = gt_areas_by_cls[cls_idx]
            dets         = detections[cls_idx]

            # n_gt: all GT boxes in this size bin
            n_gt = sum(1 for a in all_gt_areas if min_a <= a < max_a)
            if n_gt == 0:
                continue

            # Build TP/conf arrays: TP only if matched AND GT is in this size bin
            conf_list, tp_list = [], []
            for conf, is_tp, gt_area in dets:
                conf_list.append(conf)
                tp_list.append(
                    1 if (is_tp and gt_area is not None and min_a <= gt_area < max_a)
                    else 0
                )

            ap = _compute_ap(
                np.array(tp_list, dtype=float),
                np.array(conf_list),
                n_gt,
            )
            per_class_ap.append(ap)

        results[bin_name] = float(np.mean(per_class_ap)) if per_class_ap else 0.0

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Training curve and confusion matrix helpers
# ──────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix_12x12(cm, class_names, save_path, title, normalize=True):
    """Plot a (nc+1)×(nc+1) confusion matrix including background class.

    Matrix convention (ultralytics): rows=predicted, cols=true.
    Normalizing by column (true class) → diagonal shows per-class recall.
    """
    labels = list(class_names) + ['background']
    n = len(labels)

    if normalize:
        col_sums = cm.sum(axis=0, keepdims=True)
        cm_plot = np.where(col_sums > 0, cm / (col_sums + 1e-9), 0.0)
    else:
        cm_plot = cm.astype(float)

    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(cm_plot, cmap='Blues', vmin=0.0, vmax=1.0 if normalize else None,
                   interpolation='none', aspect='auto')

    threshold = 0.45
    for i in range(n):
        for j in range(n):
            val = cm_plot[i, j]
            if val < 0.005:
                continue
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if val > threshold else 'black')

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('True Class', fontsize=11, labelpad=8)
    ax.set_ylabel('Predicted Class', fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, pad=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Fraction' if normalize else 'Count', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved CM: {save_path}")


def plot_losses_and_metrics(results_csv, save_dir):
    """Read results.csv and plot train/val losses and mAP curves."""
    results_csv = Path(results_csv)
    if not results_csv.exists():
        print(f"  results.csv not found: {results_csv}")
        return

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df['epoch'].values

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('YOLOv11s Small Object (imgsz=1280) — Training Curves', fontsize=14)

    loss_pairs = [
        ('train/box_loss', 'val/box_loss', 'Box Loss'),
        ('train/cls_loss', 'val/cls_loss', 'Classification Loss'),
        ('train/dfl_loss', 'val/dfl_loss', 'DFL Loss'),
    ]
    for ax, (tr_col, val_col, label) in zip(axes[0], loss_pairs):
        ax.plot(epochs, df[tr_col].values, label='train', linewidth=1.5)
        ax.plot(epochs, df[val_col].values, label='val', linewidth=1.5, linestyle='--')
        ax.set_title(label, fontsize=11)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    metric_cols = [
        ('metrics/mAP50(B)', 'mAP@50'),
        ('metrics/mAP50-95(B)', 'mAP@50-95'),
        ('metrics/precision(B)', 'metrics/recall(B)', 'Precision / Recall'),
    ]
    for ax, item in zip(axes[1], metric_cols):
        if len(item) == 2:
            col, label = item
            ax.plot(epochs, df[col].values, linewidth=1.5, color='tab:blue')
            ax.set_title(label, fontsize=11)
        else:
            p_col, r_col, label = item
            ax.plot(epochs, df[p_col].values, label='precision', linewidth=1.5)
            ax.plot(epochs, df[r_col].values, label='recall', linewidth=1.5, linestyle='--')
            ax.legend(fontsize=9)
            ax.set_title(label, fontsize=11)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value')
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path(save_dir) / 'training_curves.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved training curves: {out}")

    # Save losses as JSON for programmatic access
    loss_data = {
        'epochs':          epochs.tolist(),
        'train_box_loss':  df['train/box_loss'].tolist(),
        'train_cls_loss':  df['train/cls_loss'].tolist(),
        'train_dfl_loss':  df['train/dfl_loss'].tolist(),
        'val_box_loss':    df['val/box_loss'].tolist(),
        'val_cls_loss':    df['val/cls_loss'].tolist(),
        'val_dfl_loss':    df['val/dfl_loss'].tolist(),
        'mAP50':           df['metrics/mAP50(B)'].tolist(),
        'mAP50_95':        df['metrics/mAP50-95(B)'].tolist(),
        'precision':       df['metrics/precision(B)'].tolist(),
        'recall':          df['metrics/recall(B)'].tolist(),
    }
    with open(Path(save_dir) / 'losses.json', 'w') as f:
        json.dump(loss_data, f, indent=2)
    print(f"  Saved loss history: {Path(save_dir) / 'losses.json'}")


def extract_and_save_confusion_matrix(model, data_yaml, save_dir, device, split='val'):
    """Run model.val() with plots=True to extract the confusion matrix, save as npy + png."""
    save_dir = Path(save_dir)
    cm_dir = save_dir / 'confusion_matrices'
    cm_dir.mkdir(exist_ok=True)

    print(f"\n  Extracting confusion matrix on {split} split...")
    try:
        val_metrics = model.val(
            data=data_yaml,
            split=split,
            device=device,
            plots=True,
            project=str(cm_dir),
            name=f'cm_{split}',
            exist_ok=True,
            verbose=False,
        )
        cm_raw = val_metrics.confusion_matrix.matrix   # (nc+1, nc+1)
    except Exception as e:
        print(f"  WARNING: confusion matrix extraction failed for {split}: {e}")
        return

    np.save(save_dir / f'confusion_matrix_{split}.npy', cm_raw)

    plot_confusion_matrix_12x12(
        cm=cm_raw,
        class_names=CLASS_NAMES,
        save_path=save_dir / f'confusion_matrix_{split}_normalized.png',
        title=f'Confusion Matrix — {split.capitalize()} Set (12×12, normalized by true class)',
        normalize=True,
    )
    plot_confusion_matrix_12x12(
        cm=cm_raw,
        class_names=CLASS_NAMES,
        save_path=save_dir / f'confusion_matrix_{split}_counts.png',
        title=f'Confusion Matrix — {split.capitalize()} Set (12×12, raw counts)',
        normalize=False,
    )
    print(f"  Confusion matrix saved: {save_dir / f'confusion_matrix_{split}.npy'}")


def evaluate_model(model, images_file: str, eval_imgsz: int,
                   data_yaml: str, split: str = 'val', device: int = 0) -> dict:
    """Full evaluation: Ultralytics val() for mAP50/mAP50-95 + custom AP_S/M/L."""
    from ultralytics import YOLO as _YOLO

    print(f"\n  Running model.val() on {split} split...")
    val_metrics = model.val(
        data=data_yaml,
        split=split,
        device=device,
        verbose=False,
        imgsz=eval_imgsz,
    )

    # Per-class AP50
    per_class_ap50 = {}
    if hasattr(val_metrics.box, 'ap50') and hasattr(val_metrics.box, 'ap_class_index'):
        for idx, cls_idx in enumerate(val_metrics.box.ap_class_index):
            per_class_ap50[CLASS_NAMES[int(cls_idx)]] = round(float(val_metrics.box.ap50[idx]), 4)

    summary = {
        'mAP50':          round(float(val_metrics.box.map50), 4),
        'mAP50_95':       round(float(val_metrics.box.map),   4),
        'precision':      round(float(val_metrics.box.mp),    4),
        'recall':         round(float(val_metrics.box.mr),    4),
        'per_class_AP50': per_class_ap50,
    }

    # Size-stratified AP
    size_ap = compute_size_stratified_ap(model, images_file, eval_imgsz)
    summary.update(size_ap)

    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_small_object(data_yaml: str, epochs: int = 50, batch: int = 16,
                       device: int = 0, project: str = 'runs/yolov11s_small_object',
                       workers: int = 0) -> tuple:
    """Train YOLOv11s with small-object sensitivity — zero augmentation."""
    from ultralytics import YOLO

    name = f"yolov11s_small_obj_imgsz1280_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("=" * 65)
    print("YOLOV11S — SMALL OBJECT SENSITIVITY TRAINING")
    print("=" * 65)
    print("vs baseline:")
    print("  imgsz       : 1280   (baseline: 640)  — 4× pixels per small object")
    print("  multi_scale : 0.0   (disabled — ROCm JIT per unique shape kills speed)")
    print("  workers     : 0     (disabled — avoids /dev/shm bus error on ROCm + fp16)")
    print("  ALL augmentation: explicitly ZERO (hsv, translate, scale, erasing, etc.)")
    print("  save_period : 1     — checkpoint saved every epoch")
    print()

    model = YOLO('yolo11s.pt')

    results = model.train(
        data        = data_yaml,
        epochs      = epochs,
        batch       = batch,
        imgsz       = 1280,
        device      = device,
        project     = project,
        name        = name,
        exist_ok    = True,
        optimizer   = 'SGD',
        lr0         = 0.01,
        workers     = 0,         # hardcoded 0: ROCm + fp16 + large batches exhaust /dev/shm
                                 # with any workers > 0. Single-process loading is stable.
        save        = True,
        save_period = 1,         # checkpoint every epoch — stop when mAP saturates
        val         = True,
        plots       = True,
        # ── Small object techniques ───────────────────────────────────
        multi_scale = 0.0,       # DISABLED: on ROCm, each unique size triggers separate JIT
                                 # compilation (minutes each). Fixed imgsz=1280 compiles once.
        # ── ALL augmentation explicitly zeroed ───────────────────────
        half        = True,      # fp16 — forces tensor core usage; ROCm AMP defaults to fp32
        augment     = False,     # TTA off
        hsv_h       = 0.0,       # no hue jitter
        hsv_s       = 0.0,       # no saturation jitter
        hsv_v       = 0.0,       # no brightness jitter
        degrees     = 0.0,       # no rotation
        translate   = 0.0,       # no translation
        scale       = 0.0,       # no scale jitter
        shear       = 0.0,       # no shear
        perspective = 0.0,       # no perspective
        flipud      = 0.0,       # no vertical flip
        fliplr      = 0.0,       # no horizontal flip
        mosaic      = 0.0,       # no mosaic
        mixup       = 0.0,       # no mixup
        copy_paste  = 0.0,       # no copy-paste
        erasing     = 0.0,       # no random erasing
    )

    save_dir = Path(results.save_dir)
    return model, save_dir


# ──────────────────────────────────────────────────────────────────────────────
# Comparison report
# ──────────────────────────────────────────────────────────────────────────────

def print_comparison(baseline: dict, small_obj: dict):
    print("\n" + "=" * 65)
    print("COMPARISON: Baseline vs Small-Object Model (val set)")
    print("=" * 65)

    metrics = ['mAP50', 'mAP50_95', 'mAP@0.5', 'AP_S', 'AP_M', 'AP_L', 'precision', 'recall']
    display = {
        'mAP50':    'mAP@0.50   ',
        'mAP50_95': 'mAP@0.5:0.95',
        'mAP@0.5':  'mAP@0.5 (custom)',
        'AP_S':     'AP_S  (<32²px) ',
        'AP_M':     'AP_M (32²-96²) ',
        'AP_L':     'AP_L  (>96²px) ',
        'precision':'Precision      ',
        'recall':   'Recall         ',
    }

    for m in metrics:
        b = baseline.get(m)
        s = small_obj.get(m)
        if b is None or s is None:
            continue
        delta = s - b
        sign  = '+' if delta >= 0 else ''
        flag  = ' ↑' if delta > 0.001 else (' ↓' if delta < -0.001 else '  ')
        print(f"  {display[m]}: {b:.4f}  →  {s:.4f}  ({sign}{delta:.4f}){flag}")

    print()
    print("  Per-class AP@0.50:")
    all_cls = sorted(set(list(baseline.get('per_class_AP50', {}).keys()) +
                         list(small_obj.get('per_class_AP50', {}).keys())))
    for cls in all_cls:
        b = baseline.get('per_class_AP50', {}).get(cls, 0.0)
        s = small_obj.get('per_class_AP50', {}).get(cls, 0.0)
        delta = s - b
        sign  = '+' if delta >= 0 else ''
        flag  = ' ↑' if delta > 0.005 else (' ↓' if delta < -0.005 else '  ')
        print(f"    {cls:<20s}: {b:.4f} → {s:.4f}  ({sign}{delta:.4f}){flag}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    import matplotlib
    matplotlib.use('Agg')

    parser = argparse.ArgumentParser(description='YOLOv11s Small Object Sensitivity Training')
    parser.add_argument('--setup',            action='store_true',
                        help='Create symlinks + image-list files + dataset.yaml, then exit')
    parser.add_argument('--data',             type=str,   default=None,
                        help='Path to dataset.yaml (default: auto-detect in DATASET_ROOT)')
    parser.add_argument('--epochs',           type=int,   default=50)
    parser.add_argument('--batch',            type=int,   default=16)
    parser.add_argument('--device',           type=int,   default=0)
    parser.add_argument('--project',          type=str,   default='runs/yolov11s_small_object')
    parser.add_argument('--workers',          type=int,   default=0)
    parser.add_argument('--baseline-weights', type=str,   default=None,
                        help='Path to baseline best.pt to evaluate for comparison')
    parser.add_argument('--eval-only',        type=str,   default=None,
                        help='Skip training; evaluate this checkpoint for AP_S/M/L')
    args = parser.parse_args()

    print("=" * 65)
    print("ENVIRONMENT")
    print("=" * 65)
    import torch as _torch
    print(f"  PyTorch   : {_torch.__version__}")
    print(f"  CUDA/ROCm : {'YES — ' + _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else 'NO'}")
    try:
        import ultralytics as _ul
        print(f"  Ultralytics: {_ul.__version__}")
    except ImportError:
        print("ERROR: ultralytics not installed"); sys.exit(1)

    # Dataset setup
    data_yaml = args.data or str(DATASET_ROOT / 'dataset.yaml')
    if args.setup or not Path(data_yaml).exists():
        print("\nSetting up dataset...")
        data_yaml = setup_dataset(DATASET_ROOT)
        if args.setup:
            print("Setup complete. Run without --setup to train.")
            return

    val_images_file = str(DATASET_ROOT / 'val_images.txt')
    if not Path(val_images_file).exists():
        print("val_images.txt not found — running setup first...")
        data_yaml = setup_dataset(DATASET_ROOT)

    # Eval-only mode
    if args.eval_only:
        from ultralytics import YOLO
        print(f"\nEval-only mode: {args.eval_only}")
        model = YOLO(args.eval_only)
        imgsz = model.overrides.get('imgsz', 640)
        metrics = evaluate_model(model, val_images_file, imgsz, data_yaml,
                                  split='val', device=args.device)
        print(json.dumps(metrics, indent=2))
        return

    # Evaluate baseline if provided
    baseline_metrics = None
    if args.baseline_weights:
        from ultralytics import YOLO
        print(f"\nEvaluating baseline: {args.baseline_weights}")
        bl_model = YOLO(args.baseline_weights)
        baseline_metrics = evaluate_model(bl_model, val_images_file,
                                           eval_imgsz=640,
                                           data_yaml=data_yaml,
                                           split='val', device=args.device)
        print(f"\n  Baseline mAP50={baseline_metrics['mAP50']:.4f} "
              f"AP_S={baseline_metrics['AP_S']:.4f} "
              f"AP_M={baseline_metrics['AP_M']:.4f} "
              f"AP_L={baseline_metrics['AP_L']:.4f}")

    # Train small-object model
    small_model, save_dir = train_small_object(
        data_yaml = data_yaml,
        epochs    = args.epochs,
        batch     = args.batch,
        device    = args.device,
        project   = args.project,
        workers   = args.workers,
    )

    # Plot training curves and save losses.json
    print("\n[post-training 1/3] Plotting training curves...")
    plot_losses_and_metrics(save_dir / 'results.csv', save_dir)

    # Extract confusion matrices (val + test)
    print("\n[post-training 2/3] Extracting confusion matrices...")
    for split_cm in ['val', 'test']:
        extract_and_save_confusion_matrix(
            model=small_model,
            data_yaml=data_yaml,
            save_dir=save_dir,
            device=args.device,
            split=split_cm,
        )

    # Evaluate small-object model
    print("\n[post-training 3/3] Evaluating small-object model (mAP + AP_S/M/L)...")
    small_metrics = evaluate_model(small_model, val_images_file,
                                    eval_imgsz=1280,
                                    data_yaml=data_yaml,
                                    split='val', device=args.device)

    # Save results
    output = {
        'baseline':     baseline_metrics,
        'small_object': small_metrics,
    }
    out_path = save_dir / 'size_ap_comparison.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved comparison → {out_path}")

    # Print comparison
    if baseline_metrics:
        print_comparison(baseline_metrics, small_metrics)
    else:
        print("\nSmall-Object Model Results:")
        for k in ['mAP50', 'mAP50_95', 'AP_S', 'AP_M', 'AP_L']:
            print(f"  {k}: {small_metrics.get(k, 'N/A')}")
        print("\nNote: pass --baseline-weights <path> to see comparison table.")

    print(f"\nAll results saved to: {save_dir}")


if __name__ == '__main__':
    main()
