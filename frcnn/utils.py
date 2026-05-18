"""
Utility functions for training, evaluation, logging, and checkpoint management.

Provides:
  - Logger: detailed timestamped logging with stdout + file output
  - Checkpoint saving/loading with resume support
  - Metrics computation (mAP, per-class AP, COCO-style AP_S/AP_M/AP_L)
  - Timing helpers for epoch-level and total training time
"""

import os
import sys
import time
import json
import pickle
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

# ------------------------------------------------------------------
# Logger
# ------------------------------------------------------------------


class Logger:
    """Timestamped logger writing to both stdout and a log file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.fh = open(log_path, "w", encoding="utf-8")

    def _write(self, level: str, msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {msg}"
        print(line)
        self.fh.write(line + "\n")
        self.fh.flush()

    def info(self, msg: str):
        self._write("INFO", msg)

    def warning(self, msg: str):
        self._write("WARN", msg)

    def error(self, msg: str):
        self._write("ERROR", msg)

    def close(self):
        self.fh.close()


# ------------------------------------------------------------------
# Checkpoint management
# ------------------------------------------------------------------


def save_checkpoint(
    model,
    optimizer,
    epoch: int,
    best_mAP: float,
    checkpoint_dir: Path,
    metrics: dict = None,
    name: str = None,
):
    """Save a training checkpoint."""
    if name is None:
        name = f"checkpoint_epoch_{epoch:03d}.pth"
    checkpoint_path = checkpoint_dir / name
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_mAP": best_mAP,
        "metrics": metrics or {},
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_latest_checkpoint(checkpoint_dir: Path, model, optimizer=None):
    """Load the most recent checkpoint from a directory.

    Returns:
        (epoch, best_mAP, checkpoint_path) or (None, None, None) if no checkpoints.
    """
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pth"))
    if not checkpoints:
        return None, None, None

    latest = checkpoints[-1]
    ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["epoch"], ckpt.get("best_mAP", 0.0), str(latest)


# ------------------------------------------------------------------
# Metrics computation (COCO-style)
# ------------------------------------------------------------------


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.
    boxes: (N, 4) in (xmin, ymin, xmax, ymax) format.
    Returns: (N, M) matrix of IoUs.
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)
    return iou


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute average precision given recall/precision curves (Pascal VOC style)."""
    # Clamp precision and recall to valid ranges before integration
    precision = np.clip(precision, 0.0, 1.0)
    recall = np.clip(recall, 0.0, 1.0)
    # Append sentinel values
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    # Smooth the precision curve
    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])

    # Compute precision at each threshold
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
    return ap


def compute_confusion_matrix(
    predictions: list,
    ground_truths: list,
    num_classes: int,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Object-detection confusion matrix.

    Inputs use Faster-R-CNN's 1-indexed label convention (0 is background and
    never appears in GT/pred). Internally we map label k -> matrix index k-1,
    so object classes occupy rows/cols 0..num_classes-1 and row/col
    `num_classes` is the background slot.

    Convention: rows = ground-truth class, cols = predicted class.
        matrix[c, c']            : GT class c matched (IoU>=thr) to pred class c'
                                   (diagonal = TP, off-diagonal = misclassification)
        matrix[c, num_classes]   : GT class c unmatched (FN)
        matrix[num_classes, c']  : pred class c' unmatched (FP)
        matrix[num_classes, num_classes] is always 0.

    Matching: per image, predictions are processed in descending score order
    and each is greedy-matched to its highest-IoU still-unmatched GT.
    """
    bg = num_classes
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    gt_by_image = {gt["image_id"].item(): gt for gt in ground_truths}
    pred_by_image = {pred["image_id"].item(): pred for pred in predictions}
    image_ids = set(gt_by_image.keys()) | set(pred_by_image.keys())

    for img_id in sorted(image_ids):
        gt = gt_by_image.get(img_id)
        pred = pred_by_image.get(img_id)

        gt_boxes  = gt["boxes"]  if gt is not None else torch.zeros((0, 4))
        gt_labels = gt["labels"] if gt is not None else torch.zeros((0,), dtype=torch.long)

        pred_boxes  = pred["boxes"]  if pred is not None else torch.zeros((0, 4))
        pred_labels = pred["labels"] if pred is not None else torch.zeros((0,), dtype=torch.long)
        pred_scores = pred["scores"] if pred is not None else torch.zeros((0,), dtype=torch.float)

        # No preds -> every GT is an FN
        if len(pred_boxes) == 0:
            for lb in gt_labels:
                matrix[int(lb.item()) - 1, bg] += 1
            continue

        # No GT -> every pred is an FP
        if len(gt_boxes) == 0:
            for lb in pred_labels:
                matrix[bg, int(lb.item()) - 1] += 1
            continue

        # Sort preds by descending score, then greedy-match each to its
        # highest-IoU unmatched GT.
        order = torch.argsort(pred_scores, descending=True)
        pred_boxes_s  = pred_boxes[order]
        pred_labels_s = pred_labels[order]

        ious = box_iou(pred_boxes_s, gt_boxes)  # (P, G)
        gt_matched   = torch.zeros(len(gt_boxes),     dtype=torch.bool)
        pred_matched = torch.zeros(len(pred_boxes_s), dtype=torch.bool)

        for p_idx in range(len(pred_boxes_s)):
            row = ious[p_idx].clone()
            if gt_matched.any():
                row[gt_matched] = -1.0  # exclude already-claimed GTs
            max_iou, max_gt_idx = row.max(0)
            if max_iou.item() >= iou_threshold:
                gt_cls   = int(gt_labels[max_gt_idx].item()) - 1
                pred_cls = int(pred_labels_s[p_idx].item()) - 1
                matrix[gt_cls, pred_cls] += 1
                gt_matched[max_gt_idx] = True
                pred_matched[p_idx]    = True

        # Unmatched preds -> FP
        for p_idx in range(len(pred_boxes_s)):
            if not pred_matched[p_idx]:
                matrix[bg, int(pred_labels_s[p_idx].item()) - 1] += 1

        # Unmatched GT -> FN
        for g_idx in range(len(gt_boxes)):
            if not gt_matched[g_idx]:
                matrix[int(gt_labels[g_idx].item()) - 1, bg] += 1

    return matrix


def compute_coco_ap(
    predictions: list,
    ground_truths: list,
    iou_threshold: float = 0.5,
    class_names: list = None,
    compute_multi_iou: bool = True,
) -> dict:
    """
    Compute mAP and per-class AP for a set of predictions vs ground truths.

    Args:
        predictions: list of dicts, each with 'boxes', 'labels', 'scores', 'image_id'
        ground_truths: list of dicts, each with 'boxes', 'labels', 'image_id'
        iou_threshold: IoU threshold for TP/FP decision (default 0.5)
        class_names: optional list of class names for labeling
        compute_multi_iou: if True, also compute mAP@0.5:0.95 across 10 IoU thresholds

    Returns:
        dict with 'mAP', 'mAP@0.5', 'per_class_AP', 'AP_S', 'AP_M', 'AP_L',
        and (if compute_multi_iou=True) 'mAP@0.5:0.95'.
        Also includes 'confusion_matrix' as numpy array (num_classes+1 x num_classes+1).
    """
    # Group by image
    gt_by_image = defaultdict(lambda: {"boxes": [], "labels": []})
    for gt in ground_truths:
        gt_by_image[gt["image_id"].item()]["boxes"].append(gt["boxes"])
        gt_by_image[gt["image_id"].item()]["labels"].append(gt["labels"])

    # Group predictions by image
    pred_by_image = defaultdict(list)
    for pred in predictions:
        pred_by_image[pred["image_id"].item()].append(pred)

    # COCO bbox area thresholds
    SMALL = 32**2  # 1024
    MEDIUM = 96**2  # 9216

    ap_per_class = {}
    size_bins = {"small": [], "medium": [], "large": []}

    # Always evaluate all object classes (1-indexed; 0=background, excluded).
    # Initialising from class_names guarantees classes with zero predictions
    # contribute AP=0.0 to the mAP average rather than being silently dropped.
    if class_names:
        all_classes = set(range(1, len(class_names) + 1))
    else:
        all_classes = set()
        for pred in predictions:
            all_classes.update(pred["labels"].unique().tolist())
        all_classes.discard(0)  # remove background

    for cls in sorted(all_classes):
        cls = int(cls)
        # Collect all detections and gts for this class
        det_scores = []
        det_tp = []
        det_fp = []
        det_area_bin = []
        total_gt = 0
        total_gt_by_size = {"small": 0, "medium": 0, "large": 0}

        for img_id in sorted(
            set(list(gt_by_image.keys()) + list(pred_by_image.keys()))
        ):
            gt_data = gt_by_image.get(img_id, {"boxes": [], "labels": []})
            preds = [
                p for p in pred_by_image.get(img_id, []) if (p["labels"] == cls).any()
            ]

            gt_boxes = (
                torch.cat(gt_data["boxes"], dim=0)
                if gt_data["boxes"]
                else torch.zeros((0, 4))
            )
            gt_labels = (
                torch.cat(gt_data["labels"], dim=0)
                if gt_data["labels"]
                else torch.zeros((0,), dtype=torch.long)
            )
            total_gt += (gt_labels == cls).sum().item()

            # Count GT boxes of this class by size (for per-size recall denominator)
            cls_gt_boxes = gt_boxes[gt_labels == cls]
            for gb in cls_gt_boxes:
                gt_a = ((gb[2] - gb[0]) * (gb[3] - gb[1])).item()
                if gt_a < SMALL:
                    total_gt_by_size["small"] += 1
                elif gt_a < MEDIUM:
                    total_gt_by_size["medium"] += 1
                else:
                    total_gt_by_size["large"] += 1

            if len(preds) == 0:
                continue

            # Sort by score
            preds = sorted(preds, key=lambda x: x["scores"].max(), reverse=True)

            gt_matched = torch.zeros(len(cls_gt_boxes), dtype=torch.bool)

            for pred in preds:
                pred_boxes = pred["boxes"]
                scores = pred["scores"]
                pred_labels = pred["labels"]

                if len(pred_boxes) == 0:
                    continue

                for i, (pb, sc, pl) in enumerate(zip(pred_boxes, scores, pred_labels)):
                    if pl != cls:
                        continue

                    det_scores.append(sc.item())

                    if len(cls_gt_boxes) == 0:
                        det_tp.append(0.0)
                        det_fp.append(1.0)
                        det_area_bin.append(None)
                        continue

                    ious = box_iou(pb.unsqueeze(0), cls_gt_boxes)[0]
                    max_iou, max_idx = ious.max(), ious.argmax()

                    if max_iou >= iou_threshold and not gt_matched[max_idx]:
                        gt_box = cls_gt_boxes[max_idx]
                        gt_area = (
                            (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
                        ).item()
                        if gt_area < SMALL:
                            area_bin = "small"
                        elif gt_area < MEDIUM:
                            area_bin = "medium"
                        else:
                            area_bin = "large"
                        det_tp.append(1.0)
                        det_fp.append(0.0)
                        gt_matched[max_idx] = True
                    else:
                        det_tp.append(0.0)
                        det_fp.append(1.0)
                        area_bin = None

                    det_area_bin.append(area_bin)

        if len(det_scores) == 0:
            ap_per_class[cls] = 0.0
            continue

        # Sort by score descending
        idx = np.argsort(det_scores)[::-1]
        det_tp = np.array(det_tp)[idx]
        det_fp = np.array(det_fp)[idx]
        det_area_bin = np.array(det_area_bin)[idx]

        cumsum_tp = np.cumsum(det_tp)
        cumsum_fp = np.cumsum(det_fp)

        recall = cumsum_tp / max(total_gt, 1)
        precision = cumsum_tp / (cumsum_tp + cumsum_fp)

        ap = compute_ap(recall, precision)
        ap_per_class[cls] = ap

        # Per-size AP: include ALL detections in the PR curve, but credit a
        # detection as TP only if it matched a GT of the correct size bin.
        # FPs (det_area_bin=None) and TPs matched to a different-size GT are
        # both counted as FP here — matching official COCO-style size-AP semantics.
        # Previously this only masked TPs for each bin, making s_fp always zero
        # and reducing AP_S/M/L to mere recall. Fixed.
        for size_cat in ["small", "medium", "large"]:
            if total_gt_by_size[size_cat] == 0:
                continue
            s_tp = np.array([
                1.0 if (t == 1.0 and b == size_cat) else 0.0
                for t, b in zip(det_tp, det_area_bin)
            ])
            s_fp = 1.0 - s_tp
            if s_tp.sum() == 0:
                # No TPs for this size bin → AP = 0; skip to avoid degenerate curve
                size_bins[size_cat].append(0.0)
                continue
            s_recall = np.cumsum(s_tp) / total_gt_by_size[size_cat]
            s_prec = np.cumsum(s_tp) / (np.cumsum(s_tp) + np.cumsum(s_fp) + 1e-6)
            size_bins[size_cat].append(compute_ap(s_recall, s_prec))

    # Aggregate mAP
    mAP = np.mean(list(ap_per_class.values())) if ap_per_class else 0.0

    result = {
        "mAP": mAP,
        "mAP@0.5": mAP,
        "per_class_AP": ap_per_class,
        "size_bins": {k: np.mean(v) if v else 0.0 for k, v in size_bins.items()},
        "AP_S": np.mean(size_bins["small"]) if size_bins["small"] else 0.0,
        "AP_M": np.mean(size_bins["medium"]) if size_bins["medium"] else 0.0,
        "AP_L": np.mean(size_bins["large"]) if size_bins["large"] else 0.0,
    }

    # Compute confusion matrix at IoU=0.5 (standard COCO convention)
    num_classes = len(class_names) if class_names else 11
    confusion_mat = compute_confusion_matrix(
        predictions, ground_truths, num_classes, iou_threshold=0.5
    )
    result["confusion_matrix"] = confusion_mat

    # Compute mAP@0.5:0.95 if requested
    if compute_multi_iou:
        iou_thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        map_per_iou = []
        for iou_t in iou_thresholds:
            ap_per_class_iou = _compute_ap_per_class_at_iou(
                predictions, ground_truths, gt_by_image, pred_by_image, iou_t, class_names
            )
            map_per_iou.append(np.mean(list(ap_per_class_iou.values())) if ap_per_class_iou else 0.0)
        result["mAP@0.5:0.95"] = np.mean(map_per_iou)

    return result


def _compute_ap_per_class_at_iou(
    predictions: list,
    ground_truths: list,
    gt_by_image: dict,
    pred_by_image: dict,
    iou_threshold: float,
    class_names: list = None,
) -> dict:
    """
    Compute per-class AP at a specific IoU threshold.
    Internal helper for mAP@0.5:0.95 computation.
    """
    ap_per_class = {}
    # Mirror the same all_classes logic as compute_coco_ap: 1-indexed, all classes.
    all_classes = set(range(1, len(class_names) + 1)) if class_names else set()
    if not class_names:
        for pred in predictions:
            all_classes.update(pred["labels"].unique().tolist())
        all_classes.discard(0)

    SMALL = 32**2
    MEDIUM = 96**2

    for cls in sorted(all_classes):
        cls = int(cls)
        det_scores = []
        det_tp = []
        det_fp = []
        total_gt = 0

        for img_id in sorted(
            set(list(gt_by_image.keys()) + list(pred_by_image.keys()))
        ):
            gt_data = gt_by_image.get(img_id, {"boxes": [], "labels": []})
            preds = [
                p for p in pred_by_image.get(img_id, []) if (p["labels"] == cls).any()
            ]

            gt_boxes = (
                torch.cat(gt_data["boxes"], dim=0)
                if gt_data["boxes"]
                else torch.zeros((0, 4))
            )
            gt_labels = (
                torch.cat(gt_data["labels"], dim=0)
                if gt_data["labels"]
                else torch.zeros((0,), dtype=torch.long)
            )
            total_gt += (gt_labels == cls).sum().item()

            if len(preds) == 0:
                continue

            preds = sorted(preds, key=lambda x: x["scores"].max(), reverse=True)
            
            cls_gt_boxes = gt_boxes[gt_labels == cls]
            gt_matched = torch.zeros(len(cls_gt_boxes), dtype=torch.bool)

            for pred in preds:
                pred_boxes = pred["boxes"]
                scores = pred["scores"]
                pred_labels = pred["labels"]

                if len(pred_boxes) == 0:
                    continue

                for pb, sc, pl in zip(pred_boxes, scores, pred_labels):
                    if pl != cls:
                        continue

                    det_scores.append(sc.item())

                    if len(cls_gt_boxes) == 0:
                        det_tp.append(0.0)
                        det_fp.append(1.0)
                        continue

                    ious = box_iou(pb.unsqueeze(0), cls_gt_boxes)[0]
                    max_iou, max_idx = ious.max(), ious.argmax()

                    if max_iou >= iou_threshold and not gt_matched[max_idx]:
                        det_tp.append(1.0)
                        det_fp.append(0.0)
                        gt_matched[max_idx] = True
                    else:
                        det_tp.append(0.0)
                        det_fp.append(1.0)

        if len(det_scores) == 0:
            ap_per_class[cls] = 0.0
            continue

        idx = np.argsort(det_scores)[::-1]
        det_tp = np.array(det_tp)[idx]
        det_fp = np.array(det_fp)[idx]

        cumsum_tp = np.cumsum(det_tp)
        cumsum_fp = np.cumsum(det_fp)

        recall = cumsum_tp / max(total_gt, 1)
        precision = cumsum_tp / (cumsum_tp + cumsum_fp)

        ap = compute_ap(recall, precision)
        ap_per_class[cls] = ap

    return ap_per_class


# ------------------------------------------------------------------
# Timing
# ------------------------------------------------------------------


class Timer:
    """Simple epoch-level and total training timer."""

    def __init__(self):
        self.epoch_start = None
        self.total_start = time.time()
        self.epoch_times = []

    def start_epoch(self):
        self.epoch_start = time.time()

    def end_epoch(self) -> float:
        elapsed = time.time() - self.epoch_start
        self.epoch_times.append(elapsed)
        return elapsed

    @property
    def total_elapsed(self) -> float:
        return time.time() - self.total_start

    def summary(self) -> dict:
        return {
            "total_time_s": self.total_elapsed,
            "avg_epoch_time_s": np.mean(self.epoch_times) if self.epoch_times else 0,
            "epoch_times": list(self.epoch_times),
        }


# ------------------------------------------------------------------
# Per-class statistics tracker
# ------------------------------------------------------------------


class MetricsTracker:
    """Track training and validation metrics per epoch."""

    def __init__(self, class_names: list):
        self.class_names = class_names
        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_time_s": [],
            "train_eval_time_s": [],
            "val_eval_time_s": [],
            "train_mAP@0.5": [],
            "train_mAP@0.5:0.95": [],
            "val_mAP@0.5": [],
            "val_mAP@0.5:0.95": [],
            "train_AP_S": [],
            "train_AP_M": [],
            "train_AP_L": [],
            "val_AP_S": [],
            "val_AP_M": [],
            "val_AP_L": [],
            "train_per_class_AP": [],
            "val_per_class_AP": [],
            "train_confusion_matrix": [],
            "val_confusion_matrix": [],
            "total_time_s": [],
        }

    def update(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_time_s: float,
        train_eval_time_s: float,
        val_eval_time_s: float,
        train_metrics: dict,
        val_metrics: dict,
        total_time_s: float,
    ):
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["train_time_s"].append(train_time_s)
        self.history["train_eval_time_s"].append(train_eval_time_s)
        self.history["val_eval_time_s"].append(val_eval_time_s)
        self.history["train_mAP@0.5"].append(train_metrics.get("mAP@0.5", 0))
        self.history["train_mAP@0.5:0.95"].append(train_metrics.get("mAP@0.5:0.95", 0))
        self.history["val_mAP@0.5"].append(val_metrics.get("mAP@0.5", 0))
        self.history["val_mAP@0.5:0.95"].append(val_metrics.get("mAP@0.5:0.95", 0))
        self.history["train_AP_S"].append(train_metrics.get("AP_S", 0))
        self.history["train_AP_M"].append(train_metrics.get("AP_M", 0))
        self.history["train_AP_L"].append(train_metrics.get("AP_L", 0))
        self.history["val_AP_S"].append(val_metrics.get("AP_S", 0))
        self.history["val_AP_M"].append(val_metrics.get("AP_M", 0))
        self.history["val_AP_L"].append(val_metrics.get("AP_L", 0))
        self.history["train_per_class_AP"].append(train_metrics.get("per_class_AP", {}))
        self.history["val_per_class_AP"].append(val_metrics.get("per_class_AP", {}))
        self.history["train_confusion_matrix"].append(train_metrics.get("confusion_matrix"))
        self.history["val_confusion_matrix"].append(val_metrics.get("confusion_matrix"))
        self.history["total_time_s"].append(total_time_s)

    def to_json(self, path: str):
        def make_serializable(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(make_serializable(item) for item in obj)
            return obj

        serializable_history = make_serializable(self.history)
        with open(path, "w") as f:
            json.dump(serializable_history, f, indent=2)

    def to_pickle(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.history, f)


# ------------------------------------------------------------------
# Undersampling helper
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Plotting helpers
# ------------------------------------------------------------------


def plot_confusion_matrix_12x12(matrix, class_names, save_path, title, normalize=True):
    """Plot a (nc+1)×(nc+1) confusion matrix PNG including background class.

    FRCNN convention: rows=true (GT), cols=predicted.
    Normalizing by row (true class) → diagonal shows per-class recall.
    Last row/col label = 'background' (unmatched FP/FN).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = list(class_names) + ['background']
    n = len(labels)
    cm = np.array(matrix, dtype=float)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.where(row_sums > 0, cm / (row_sums + 1e-9), 0.0)
    else:
        cm_plot = cm.copy()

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
    ax.set_xlabel('Predicted Class', fontsize=11, labelpad=8)
    ax.set_ylabel('True Class (GT)', fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, pad=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Fraction' if normalize else 'Count', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved CM: {save_path}")


def plot_training_curves(history, save_dir):
    """Plot train/val losses and val mAP curves from MetricsTracker.history."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    save_dir = Path(save_dir)
    epochs = history.get('epoch', [])
    if not epochs:
        print("  No epoch data to plot.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Faster R-CNN Baseline — Training Curves', fontsize=14)

    # Loss curves
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], label='train loss', linewidth=1.5)
    ax.plot(epochs, history['val_loss'],   label='val loss',   linewidth=1.5, linestyle='--')
    ax.set_title('Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # mAP curves
    ax = axes[1]
    ax.plot(epochs, history['val_mAP@0.5'],       label='val mAP@0.5',       linewidth=1.5)
    ax.plot(epochs, history['val_mAP@0.5:0.95'],  label='val mAP@0.5:0.95',  linewidth=1.5, linestyle='--')
    ax.set_title('mAP')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('mAP')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # AP by size
    ax = axes[2]
    ax.plot(epochs, history['val_AP_S'], label='AP_S (small)',  linewidth=1.5)
    ax.plot(epochs, history['val_AP_M'], label='AP_M (medium)', linewidth=1.5)
    ax.plot(epochs, history['val_AP_L'], label='AP_L (large)',  linewidth=1.5)
    ax.set_title('AP by Object Size')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('AP')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = save_dir / 'training_curves.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved training curves: {out}")

    # Also write a compact JSON summary for programmatic access
    loss_data = {
        'epochs':           epochs,
        'train_loss':       history['train_loss'],
        'val_loss':         history['val_loss'],
        'val_mAP50':        history['val_mAP@0.5'],
        'val_mAP50_95':     history['val_mAP@0.5:0.95'],
        'val_AP_S':         history['val_AP_S'],
        'val_AP_M':         history['val_AP_M'],
        'val_AP_L':         history['val_AP_L'],
        'val_eval_time_s':  history['val_eval_time_s'],
        'train_time_s':     history['train_time_s'],
    }

    def _to_python(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        if isinstance(obj, list):
            return [_to_python(x) for x in obj]
        return obj

    loss_data = {k: _to_python(v) for k, v in loss_data.items()}
    with open(save_dir / 'losses.json', 'w') as f:
        json.dump(loss_data, f, indent=2)
    print(f"  Saved loss history: {save_dir / 'losses.json'}")


def undersample_majority_classes(
    entries: list,
    dataset_root: str,
    pkl_path: str = "dataset_analysis.pkl",
    cap_multiplier: float = 2.5,
    preserve_threshold: float = 0.7,
) -> list:
    """
    Conservatively undersample entries belonging to over-represented classes.

    entries: list of (img_rel, json_rel) tuples from IDDDataset.
    For each entry the JSON annotation is parsed to discover which classes
    it contains. Entries from over-represented classes are randomly dropped
    until all class counts are capped at cap_multiplier * median_count.
    Preserves at least preserve_threshold of original entries.
    """
    import json as _json
    import random as _random

    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"dataset_analysis.pkl not found at {pkl_path}.\n"
            "Please run 'python analyze_dataset.py' first."
        )

    with open(pkl_path, "rb") as f:
        analysis = pickle.load(f)

    cap = analysis["undersample_cap"]
    total_entries = len(entries)

    from config import CLASSES as _CLASSES
    _valid_classes = set(_CLASSES)

    class_entry_counts = defaultdict(int)
    entry_classes = {}  # entry tuple -> list of class_names in that image

    for entry in entries:
        _, json_rel = entry
        json_path = os.path.join(dataset_root, json_rel)
        if not os.path.exists(json_path):
            continue
        try:
            with open(json_path) as f:
                raw = _json.load(f)
            classes_in_img = [
                obj["name"] for obj in raw
                if obj.get("name", "") in _valid_classes
            ]
        except Exception:
            continue
        entry_classes[entry] = classes_in_img
        for cls in classes_in_img:
            class_entry_counts[cls] += 1

    keep = {entry: True for entry in entries}

    changed = True
    while changed:
        changed = False
        for cls, count in list(class_entry_counts.items()):
            if count > cap:
                candidates = [
                    e for e, classes in entry_classes.items()
                    if keep.get(e, False) and cls in classes
                ]
                if not candidates:
                    continue
                drop_entry = _random.choice(candidates)
                keep[drop_entry] = False
                for c in entry_classes[drop_entry]:
                    class_entry_counts[c] -= 1
                changed = True

    kept_count = sum(1 for v in keep.values() if v)
    min_keep = int(total_entries * preserve_threshold)
    if kept_count < min_keep:
        raise RuntimeError(
            f"Undersampling would drop too many entries: {kept_count} would remain "
            f"but we need at least {min_keep} ({preserve_threshold*100:.0f}% of {total_entries})"
        )

    kept_entries = [e for e, k in keep.items() if k]
    _random.shuffle(kept_entries)
    return kept_entries
