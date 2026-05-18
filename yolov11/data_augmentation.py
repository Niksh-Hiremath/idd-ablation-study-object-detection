"""
YOLOv11s Data Augmentation Training Pipeline for IDD Detection 95K
===================================================================
11 classes (pole and vehicle fallback dropped from original dataset).

Augmentation strategy: augment=False disables mosaic/mixup/copy-paste and
flips, but HSV jitter, random erasing, scale, translate, degrees, shear and
perspective are left at YOLO defaults (active). This gives selective augmentation
while keeping spatial layout intact.

Active YOLO defaults (approximate):
  hsv_h=0.015, hsv_s=0.7, hsv_v=0.4
  scale=0.5, translate=0.1, degrees=0.0
  erasing=0.4, shear=0.0, perspective=0.0
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from datetime import datetime

CLASS_NAMES = [
    "autorickshaw",
    "bicycle",
    "bus",
    "car",
    "ego vehicle",
    "motorcycle",
    "person",
    "rider",
    "traffic light",
    "traffic sign",
    "truck",
]  # 11 classes; 'pole' and 'vehicle fallback' dropped from original
NC = len(CLASS_NAMES)

# COCO area thresholds (applied in original image pixel space)
COCO_SMALL = 32**2  # 1024 px²
COCO_MEDIUM = 96**2  # 9216 px²


# ---------------------------------------------------------------------------
# AP_S / AP_M / AP_L helpers
# ---------------------------------------------------------------------------


def _box_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    """IoU of two xyxy boxes."""
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / (union + 1e-9)


def _compute_ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """AP@0.5 via 101-point COCO interpolation (standard mean over 101 recall points)."""
    if n_gt == 0 or len(conf) == 0:
        return 0.0
    order = np.argsort(-conf)
    tp = tp[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1 - tp)
    rec = tp_cum / n_gt
    pre = tp_cum / (tp_cum + fp_cum + 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], pre, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(x, mrec, mpre)))


def _collect_detections(
    model,
    img_paths: list,
    eval_imgsz: int,
    iou_thresh: float = 0.5,
    batch_size: int = 16,
):
    """
    Run inference on img_paths and greedy-match predictions to GT.

    Returns
    -------
    detections      : cls_idx → list of (conf, is_tp: bool, gt_area | None)
    gt_areas_by_cls : cls_idx → list of all GT box areas (px²)
    """
    from collections import defaultdict

    detections = defaultdict(list)
    gt_areas_by_cls = defaultdict(list)

    total = len(img_paths)
    for start in range(0, total, batch_size):
        batch = img_paths[start : start + batch_size]
        if (start // batch_size) % 20 == 0:
            print(f"    [{start}/{total}] running inference...")

        results = model.predict(batch, verbose=False, imgsz=eval_imgsz)

        for result, img_path in zip(results, batch):
            ih, iw = result.orig_shape  # original H, W

            # ── Ground truth (YOLO format: cls cx cy w h, normalised) ──
            lbl_path = Path(img_path).with_suffix(".txt")
            gt_boxes = []  # [cls, xyxy_px, area_px², matched_flag]
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    c = int(parts[0])
                    cx, cy, w, h = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                    x1 = (cx - w / 2) * iw
                    y1 = (cy - h / 2) * ih
                    x2 = (cx + w / 2) * iw
                    y2 = (cy + h / 2) * ih
                    area = max(0.0, (x2 - x1) * (y2 - y1))
                    gt_boxes.append([c, np.array([x1, y1, x2, y2]), area, False])
                    gt_areas_by_cls[c].append(area)

            # ── Predictions ──────────────────────────────────────────────
            if result.boxes is None or len(result.boxes) == 0:
                continue

            pred_xyxy = result.boxes.xyxy.cpu().numpy()
            pred_conf = result.boxes.conf.cpu().numpy()
            pred_cls = result.boxes.cls.cpu().numpy().astype(int)

            # Greedy matching: highest-confidence first
            order = np.argsort(-pred_conf)
            for idx in order:
                pb = pred_xyxy[idx]
                pc = int(pred_cls[idx])
                pconf = float(pred_conf[idx])

                best_iou = iou_thresh
                best_gi = -1
                for gi, (gc, gb, ga, used) in enumerate(gt_boxes):
                    if gc != pc or used:
                        continue
                    iou_v = _box_iou(pb, gb)
                    if iou_v > best_iou:
                        best_iou = iou_v
                        best_gi = gi

                if best_gi >= 0:
                    gt_boxes[best_gi][3] = True
                    detections[pc].append((pconf, True, gt_boxes[best_gi][2]))
                else:
                    detections[pc].append((pconf, False, None))

    return detections, gt_areas_by_cls


def compute_size_stratified_ap(
    model, images_file: str, eval_imgsz: int, iou_thresh: float = 0.5
) -> dict:
    """
    Compute AP_S, AP_M, AP_L and overall mAP@0.5 (custom) over the image list.

    All detections (TPs and FPs) are included in every size-bin's PR curve.
    A detection is TP for a bin only if its matched GT falls in that bin.
    Detections matched to a wrong-size GT or unmatched are counted as FP —
    matching COCO-style size-stratified AP semantics.
    """
    img_paths = [
        l.strip() for l in Path(images_file).read_text().splitlines() if l.strip()
    ]
    print(f"\n  Size-stratified AP on {len(img_paths)} images (imgsz={eval_imgsz})...")

    t0 = time.perf_counter()
    detections, gt_areas_by_cls = _collect_detections(
        model, img_paths, eval_imgsz, iou_thresh
    )
    elapsed = time.perf_counter() - t0
    print(f"    Inference + matching done in {elapsed:.0f}s")

    BINS = {
        "mAP@0.5_custom": (0, float("inf")),  # sanity check vs Ultralytics
        "AP_S": (0, COCO_SMALL),
        "AP_M": (COCO_SMALL, COCO_MEDIUM),
        "AP_L": (COCO_MEDIUM, float("inf")),
    }

    results = {}
    for bin_name, (min_a, max_a) in BINS.items():
        per_class_ap = []
        for cls_idx in range(NC):
            all_gt_areas = gt_areas_by_cls[cls_idx]
            dets = detections[cls_idx]

            # GT count for this size bin (recall denominator)
            n_gt = sum(1 for a in all_gt_areas if min_a <= a < max_a)
            if n_gt == 0:
                continue

            # Build TP array over ALL detections (TP + FP):
            # TP only if matched AND matched GT is in this size bin.
            conf_arr = np.array([d[0] for d in dets])
            tp_arr = np.array(
                [
                    (
                        1.0
                        if (d[1] and d[2] is not None and min_a <= d[2] < max_a)
                        else 0.0
                    )
                    for d in dets
                ]
            )

            ap = _compute_ap(tp_arr, conf_arr, n_gt)
            per_class_ap.append(ap)

        results[bin_name] = float(np.mean(per_class_ap)) if per_class_ap else 0.0

    return results


# ---------------------------------------------------------------------------
# Environment check
# ---------------------------------------------------------------------------


def check_environment():
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"GPU available: YES")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        )
    else:
        print("GPU available: NO - will use CPU")

    try:
        import ultralytics

        print(f"Ultralytics version: {ultralytics.__version__}")
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)
    print("=" * 60)


# ---------------------------------------------------------------------------
# Dataset setup
# ---------------------------------------------------------------------------


def setup_dataset_structure(data_root):
    """Parse comma-separated txt files, create label symlinks, write image-only txt files.

    Raw txt files: image_rel,label_rel (Windows backslash label paths).
    Ultralytics discovers labels by replacing image extension with .txt in the
    same directory, so we symlink each label next to its image.
    """
    data_root = Path(data_root)
    for split in ["train_yolo.txt", "val_yolo.txt", "test_yolo.txt"]:
        src = data_root / split
        if not src.exists():
            continue

        with open(src) as f:
            lines = [l.strip() for l in f if l.strip()]

        img_paths = []
        for line in lines:
            parts = line.split(",")
            img_rel = parts[0].strip()
            img_abs = data_root / img_rel
            img_paths.append(str(img_abs))

            if len(parts) == 2:
                lbl_rel = parts[1].strip().replace("\\", "/")
                lbl_src = data_root / lbl_rel
                lbl_dst = img_abs.with_suffix(".txt")
                if lbl_src.exists() and not lbl_dst.exists():
                    lbl_dst.symlink_to(lbl_src)

        clean_file = data_root / split.replace("_yolo.txt", "_images.txt")
        with open(clean_file, "w") as f:
            f.write("\n".join(img_paths) + "\n")
        print(f"Written {len(img_paths)} paths -> {clean_file.name}")

    print(f"Dataset structure ready at {data_root}")


def create_dataset_yaml(data_root, output_path="dataset.yaml"):
    """Create dataset.yaml for YOLO training with 11 classes."""
    dataset_config = {
        "path": str(data_root),
        "train": "train_images.txt",
        "val": "val_images.txt",
        "test": "test_images.txt",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
        "nc": len(CLASS_NAMES),
    }
    with open(output_path, "w") as f:
        yaml.dump(dataset_config, f, sort_keys=False)
    print(f"Created dataset config: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def plot_confusion_matrix_12x12(cm, class_names, save_path, title, normalize=True):
    """Plot a (nc+1)×(nc+1) confusion matrix including background class.

    Matrix convention (ultralytics): rows=predicted, cols=true.
    Normalizing by column (true class) → diagonal shows per-class recall.
    """
    labels = list(class_names) + ["background"]
    n = len(labels)

    if normalize:
        col_sums = cm.sum(axis=0, keepdims=True)
        cm_plot = np.where(col_sums > 0, cm / (col_sums + 1e-9), 0.0)
    else:
        cm_plot = cm.astype(float)

    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(
        cm_plot,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0 if normalize else None,
        interpolation="none",
        aspect="auto",
    )

    threshold = 0.45
    for i in range(n):
        for j in range(n):
            val = cm_plot[i, j]
            if val < 0.005:
                continue
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if val > threshold else "black",
            )

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("True Class", fontsize=11, labelpad=8)
    ax.set_ylabel("Predicted Class", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, pad=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction" if normalize else "Count", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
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
    epochs = df["epoch"].values

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("YOLOv11s Data Augmentation — Training Curves", fontsize=14)

    loss_pairs = [
        ("train/box_loss", "val/box_loss", "Box Loss"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
    ]
    for ax, (tr_col, val_col, label) in zip(axes[0], loss_pairs):
        ax.plot(epochs, df[tr_col].values, label="train", linewidth=1.5)
        ax.plot(epochs, df[val_col].values, label="val", linewidth=1.5, linestyle="--")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    metric_cols = [
        ("metrics/mAP50(B)", "mAP@50"),
        ("metrics/mAP50-95(B)", "mAP@50-95"),
        ("metrics/precision(B)", "metrics/recall(B)", "Precision / Recall"),
    ]
    for ax, item in zip(axes[1], metric_cols):
        if len(item) == 2:
            col, label = item
            ax.plot(epochs, df[col].values, linewidth=1.5, color="tab:blue")
            ax.set_title(label, fontsize=11)
        else:
            p_col, r_col, label = item
            ax.plot(epochs, df[p_col].values, label="precision", linewidth=1.5)
            ax.plot(
                epochs, df[r_col].values, label="recall", linewidth=1.5, linestyle="--"
            )
            ax.legend(fontsize=9)
            ax.set_title(label, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path(save_dir) / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved training curves: {out}")

    # Also save losses as JSON for programmatic access
    loss_data = {
        "epochs": epochs.tolist(),
        "train_box_loss": df["train/box_loss"].tolist(),
        "train_cls_loss": df["train/cls_loss"].tolist(),
        "train_dfl_loss": df["train/dfl_loss"].tolist(),
        "val_box_loss": df["val/box_loss"].tolist(),
        "val_cls_loss": df["val/cls_loss"].tolist(),
        "val_dfl_loss": df["val/dfl_loss"].tolist(),
        "mAP50": df["metrics/mAP50(B)"].tolist(),
        "mAP50_95": df["metrics/mAP50-95(B)"].tolist(),
        "precision": df["metrics/precision(B)"].tolist(),
        "recall": df["metrics/recall(B)"].tolist(),
    }
    with open(Path(save_dir) / "losses.json", "w") as f:
        json.dump(loss_data, f, indent=2)
    print(f"  Saved loss history: {Path(save_dir) / 'losses.json'}")


# ---------------------------------------------------------------------------
# Post-training evaluation
# ---------------------------------------------------------------------------


def run_post_training_eval(model, data_yaml, save_dir, device, class_names, imgsz=640):
    """Val + test evaluation: time both, generate 12×12 CMs, AP_S/M/L, save metrics summary."""
    save_dir = Path(save_dir)
    eval_dir = save_dir / "evaluation"
    eval_dir.mkdir(exist_ok=True)

    # Derive dataset root from yaml to locate images txt files
    with open(data_yaml) as f:
        _ds_cfg = yaml.safe_load(f)
    dataset_root = Path(_ds_cfg.get("path", str(Path(data_yaml).parent)))

    summary = {}

    for split in ["val", "test"]:
        print(f"\n{'='*60}")
        print(f"EVALUATING ON {split.upper()} SET")
        print(f"{'='*60}")

        split_dir = eval_dir / split
        split_dir.mkdir(exist_ok=True)

        t0 = time.perf_counter()
        try:
            metrics = model.val(
                data=data_yaml,
                split=split,
                device=device,
                plots=True,
                project=str(split_dir),
                name="run",
                exist_ok=True,
                verbose=True,
            )
            elapsed = time.perf_counter() - t0
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"  WARNING: {split} evaluation failed: {e}")
            summary[split] = {"time_seconds": round(elapsed, 2), "error": str(e)}
            continue

        # ---- Confusion matrix (12×12 with background) ----
        cm_raw = metrics.confusion_matrix.matrix  # shape (nc+1, nc+1) = (12, 12)
        assert cm_raw.shape == (
            len(class_names) + 1,
            len(class_names) + 1,
        ), f"Expected ({len(class_names)+1}, {len(class_names)+1}), got {cm_raw.shape}"

        np.save(eval_dir / f"confusion_matrix_{split}.npy", cm_raw)

        plot_confusion_matrix_12x12(
            cm=cm_raw,
            class_names=class_names,
            save_path=eval_dir / f"confusion_matrix_{split}_normalized.png",
            title=f"Confusion Matrix — {split.capitalize()} Set (12×12, normalized by true class)",
            normalize=True,
        )
        plot_confusion_matrix_12x12(
            cm=cm_raw,
            class_names=class_names,
            save_path=eval_dir / f"confusion_matrix_{split}_counts.png",
            title=f"Confusion Matrix — {split.capitalize()} Set (12×12, raw counts)",
            normalize=False,
        )

        # ---- Per-class AP ----
        per_class_ap50 = {}
        if hasattr(metrics.box, "ap50") and hasattr(metrics.box, "ap_class_index"):
            for idx, cls_idx in enumerate(metrics.box.ap_class_index):
                per_class_ap50[class_names[int(cls_idx)]] = round(
                    float(metrics.box.ap50[idx]), 4
                )

        # ---- Size-stratified AP (AP_S / AP_M / AP_L) ----
        images_file = dataset_root / f"{split}_images.txt"
        size_ap = {}
        if images_file.exists():
            print(f"\n  Computing AP_S/M/L for {split} split...")
            size_ap = compute_size_stratified_ap(
                model, str(images_file), eval_imgsz=imgsz
            )
        else:
            print(f"  WARNING: {images_file} not found — skipping AP_S/M/L for {split}")

        # ---- Summary ----
        summary[split] = {
            "time_seconds": round(elapsed, 2),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "per_class_AP50": per_class_ap50,
            "cm_shape": list(cm_raw.shape),
            **{k: round(v, 4) for k, v in size_ap.items()},
        }

        print(f"\n  {split.upper()} RESULTS:")
        print(f"    Time:      {elapsed:.1f}s ({elapsed/60:.1f} min)")
        print(f"    mAP@50:    {summary[split]['mAP50']:.4f}")
        print(f"    mAP@50-95: {summary[split]['mAP50_95']:.4f}")
        print(f"    Precision: {summary[split]['precision']:.4f}")
        print(f"    Recall:    {summary[split]['recall']:.4f}")
        if size_ap:
            print(f"    AP_S:      {size_ap.get('AP_S', 0):.4f}")
            print(f"    AP_M:      {size_ap.get('AP_M', 0):.4f}")
            print(f"    AP_L:      {size_ap.get('AP_L', 0):.4f}")
        print(f"    CM shape:  {cm_raw.shape}  ← 12×12 (11 classes + background)")

    out_path = eval_dir / "eval_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved evaluation summary: {out_path}")

    return summary


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_yolov11s(
    data_yaml,
    epochs=50,
    batch=16,
    imgsz=640,
    device=0,
    project="runs/yolov11s_augmentation",
    name=None,
    exist_ok=True,
    pretrained=True,
    optimizer="SGD",
    lr0=0.01,
    workers=8,
):
    from ultralytics import YOLO

    if name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"yolov11s_bs{batch}_ep{epochs}_img{imgsz}_{timestamp}"

    print("=" * 60)
    print("YOLOV11S AUGMENTATION TRAINING")
    print("=" * 60)

    model_name = "yolo11s.pt"
    print(f"Loading {model_name}...")
    model = YOLO(model_name)

    train_args = {
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "project": project,
        "name": name,
        "exist_ok": exist_ok,
        "pretrained": pretrained,
        "optimizer": optimizer,
        "lr0": lr0,
        "workers": workers,
        "save": True,
        "save_period": 10,
        "val": True,
        "plots": True,
        "augment": False,
        "flipud": 0.0,
        "fliplr": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
    }

    print(
        "\nINFO: Training with SELECTIVE augmentation (augment=False disables mosaic/mixup/flips; "
        "HSV jitter, erasing, scale, translate active at YOLO defaults)"
    )
    results = model.train(**train_args)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — running post-training analysis")
    print("=" * 60)

    save_dir = Path(results.save_dir)

    # 1. Plot train/val losses and mAP curves
    print("\n[1/2] Extracting losses and plotting training curves...")
    plot_losses_and_metrics(save_dir / "results.csv", save_dir)

    # 2. Val + test evaluation with 12×12 confusion matrices, AP_S/M/L, and timing
    print("\n[2/2] Running post-training evaluation (val + test)...")
    eval_summary = run_post_training_eval(
        model=model,
        data_yaml=data_yaml,
        save_dir=save_dir,
        device=device,
        class_names=CLASS_NAMES,
        imgsz=imgsz,
    )

    print("\n" + "=" * 60)
    print("ALL DONE")
    print("=" * 60)
    for split, info in eval_summary.items():
        if "error" in info:
            print(f"  {split}: ERROR - {info['error']}")
        else:
            print(
                f"  {split}: mAP50={info['mAP50']:.4f}  mAP50-95={info['mAP50_95']:.4f}"
                f"  time={info['time_seconds']:.1f}s"
            )
    print(f"\nResults saved to: {save_dir}")

    return results, model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv11s Data Augmentation Training on IDD 95K"
    )
    parser.add_argument("--data", type=str, default="dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--project", type=str, default="runs/yolov11s_augmentation")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Set up dataset structure and generate dataset.yaml, then train",
    )

    args = parser.parse_args()
    check_environment()

    if args.create_config:
        data_root = Path(__file__).parent.parent / "IDD_95kDetection"
        setup_dataset_structure(data_root)
        create_dataset_yaml(data_root, "dataset.yaml")
        args.data = "dataset.yaml"

    train_yolov11s(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        lr0=args.lr,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
