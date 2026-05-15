"""
IDD_95kDetection Dataset — Analysis Script

Analyzes class distribution and bounding box size distribution.
Saves results to dataset_analysis.pkl for use by class-imbalance training scripts.

Usage:
    python analyze_dataset.py [--dataset-root <path>]

Output:
    dataset_analysis.pkl — consumed by training scripts for class weights and undersampling.
"""

import os
import sys
import json
import pickle
from collections import defaultdict, Counter
import argparse
import time

import numpy as np

COCO_SMALL_THRESHOLD = 32**2  # 1024 px²
COCO_MEDIUM_THRESHOLD = 96**2  # 9216 px²

CLASSES = [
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
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def parse_annotation(json_path: str) -> dict:
    """Parse an IDD JSON annotation file."""
    with open(json_path, "r") as f:
        raw = json.load(f)

    objects = []
    for obj in raw:
        class_name = obj.get("name", "")
        if class_name not in CLASS_TO_IDX:
            continue
        bbox = obj["bbox"]
        xmin = int(float(bbox["xmin"]))
        ymin = int(float(bbox["ymin"]))
        xmax = int(float(bbox["xmax"]))
        ymax = int(float(bbox["ymax"]))
        area = max(0, (xmax - xmin) * (ymax - ymin))
        objects.append(
            {
                "class_name": class_name,
                "class_idx": CLASS_TO_IDX[class_name],
                "bbox": (xmin, ymin, xmax, ymax),
                "area": area,
                "width": xmax - xmin,
                "height": ymax - ymin,
            }
        )
    return {"objects": objects}


def compute_analysis(dataset_root: str, split_file: str):
    """Compute analysis stats for one split (train.txt / val.txt)."""
    split_path = os.path.join(dataset_root, split_file)
    if not os.path.exists(split_path):
        print(f"[WARNING] Split file not found: {split_path}")
        return None

    # Parse CSV split file (strip CRLF)
    entries = []
    with open(split_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)
            if len(parts) == 2:
                entries.append((parts[0].strip(), parts[1].strip()))

    class_counts = Counter()
    bbox_sizes = []
    bbox_sizes_by_class = defaultdict(list)
    images_with_class = defaultdict(set)
    total_objects = 0
    images_processed = 0

    print(f"  Processing {len(entries)} entries from {split_file}...")

    for idx, (img_rel, json_rel) in enumerate(entries):
        json_path = os.path.join(dataset_root, json_rel)
        if not os.path.exists(json_path):
            continue

        try:
            ann = parse_annotation(json_path)
        except Exception as e:
            print(f"  [ERROR] Failed to parse {json_path}: {e}")
            continue

        for obj in ann["objects"]:
            cls = obj["class_name"]
            area = obj["area"]
            class_counts[cls] += 1
            bbox_sizes.append((area, cls))
            bbox_sizes_by_class[cls].append(area)
            images_with_class[cls].add(idx)
            total_objects += 1

        images_processed += 1
        if (idx + 1) % 5000 == 0:
            print(f"  ... processed {idx + 1}/{len(entries)} entries")

    return {
        "split": split_file,
        "num_entries": len(entries),
        "images_processed": images_processed,
        "total_objects": total_objects,
        "class_counts": dict(class_counts),
        "bbox_sizes": bbox_sizes,
        "bbox_sizes_by_class": {k: list(v) for k, v in bbox_sizes_by_class.items()},
        "images_with_class": {k: len(v) for k, v in images_with_class.items()},
    }


def print_report(analysis_train, analysis_val):
    print("\n" + "=" * 70)
    print("IDD_95kDetection DATASET ANALYSIS REPORT")
    print("=" * 70)

    for split, data in [("train", analysis_train), ("val", analysis_val)]:
        if data is None:
            continue
        print(f"\n--- {split.upper()} SPLIT ---")
        print(f"  Entries in split file:     {data['num_entries']}")
        print(f"  Images with annotations:    {data['images_processed']}")
        print(f"  Total objects annotated:   {data['total_objects']}")

        print(f"\n  Class Distribution:")
        sorted_classes = sorted(data["class_counts"].items(), key=lambda x: -x[1])
        total = sum(data["class_counts"].values())
        for cls, count in sorted_classes:
            pct = 100.0 * count / total if total > 0 else 0
            print(f"    {cls:<20s}: {count:>6d}  ({pct:5.2f}%)")

        total_bboxes = len(data["bbox_sizes"])
        if total_bboxes > 0:
            small_count = sum(
                1 for a, _ in data["bbox_sizes"] if a < COCO_SMALL_THRESHOLD
            )
            medium_count = sum(
                1
                for a, _ in data["bbox_sizes"]
                if COCO_SMALL_THRESHOLD <= a < COCO_MEDIUM_THRESHOLD
            )
            large_count = sum(
                1 for a, _ in data["bbox_sizes"] if a >= COCO_MEDIUM_THRESHOLD
            )

            print(f"\n  Bounding Box Size Distribution (COCO thresholds):")
            print(
                f"    Small   (< 32²):  {small_count:>6d}  ({100*small_count/total_bboxes:5.2f}%)"
            )
            print(
                f"    Medium  (32²–96²): {medium_count:>6d}  ({100*medium_count/total_bboxes:5.2f}%)"
            )
            print(
                f"    Large   (> 96²):  {large_count:>6d}  ({100*large_count/total_bboxes:5.2f}%)"
            )


def main():
    parser = argparse.ArgumentParser(description="Analyze IDD_95kDetection dataset")
    parser.add_argument(
        "--dataset-root",
        default="/workspace/IDD_95kDetection",
        help="Path to IDD_95kDetection root directory",
    )
    parser.add_argument(
        "--output", default="dataset_analysis.pkl", help="Output .pkl file path"
    )
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    print(f"Dataset root: {dataset_root}")

    if not os.path.exists(os.path.join(dataset_root, "train")):
        print(f"[ERROR] train/ directory not found in {dataset_root}")
        sys.exit(1)
    if not os.path.exists(os.path.join(dataset_root, "val")):
        print(f"[ERROR] val/ directory not found in {dataset_root}")
        sys.exit(1)

    start_time = time.time()

    print("\nProcessing train split...")
    analysis_train = compute_analysis(dataset_root, "train.txt")

    print("\nProcessing val split...")
    analysis_val = compute_analysis(dataset_root, "val.txt")

    elapsed = time.time() - start_time
    print(f"\nAnalysis complete in {elapsed:.1f}s")

    print_report(analysis_train, analysis_val)

    combined = {
        "dataset_root": dataset_root,
        "train": analysis_train,
        "val": analysis_val,
    }

    if analysis_train and analysis_val:
        global_class_counts = Counter(analysis_train["class_counts"])
        global_class_counts.update(analysis_val["class_counts"])

        total_objects = sum(global_class_counts.values())
        num_images = (
            analysis_train["images_processed"] + analysis_val["images_processed"]
        )

        class_freq = {
            cls: global_class_counts.get(cls, 0) / max(total_objects, 1)
            for cls in CLASSES
        }

        beta = 0.9999
        eff_num = {}
        for cls in CLASSES:
            n = global_class_counts.get(cls, 0)
            eff_num[cls] = (1 - beta**n) / (1 - beta) if n > 0 else 1.0

        median_count = np.median([global_class_counts.get(cls, 0) for cls in CLASSES])
        class_weights = {}
        for cls in CLASSES:
            count = global_class_counts.get(cls, 0)
            class_weights[cls] = median_count / count if count > 0 else 1.0

        cap_multiplier = 1.5
        undersample_cap = int(cap_multiplier * median_count)
        preserve_threshold = 0.7

        combined["global_class_counts"] = {
            cls: global_class_counts.get(cls, 0) for cls in CLASSES
        }
        combined["total_objects"] = total_objects
        combined["num_images"] = num_images
        combined["class_freq"] = class_freq
        combined["eff_num"] = eff_num
        combined["class_weights"] = class_weights
        combined["undersample_cap"] = undersample_cap
        combined["preserve_threshold"] = preserve_threshold
        combined["cap_multiplier"] = cap_multiplier
        combined["coco_small_threshold"] = COCO_SMALL_THRESHOLD
        combined["coco_medium_threshold"] = COCO_MEDIUM_THRESHOLD

        all_bbox_sizes = analysis_train["bbox_sizes"] + analysis_val["bbox_sizes"]
        if all_bbox_sizes:
            small_total = sum(1 for a, _ in all_bbox_sizes if a < COCO_SMALL_THRESHOLD)
            medium_total = sum(
                1
                for a, _ in all_bbox_sizes
                if COCO_SMALL_THRESHOLD <= a < COCO_MEDIUM_THRESHOLD
            )
            large_total = sum(
                1 for a, _ in all_bbox_sizes if a >= COCO_MEDIUM_THRESHOLD
            )
            combined["bbox_size_totals"] = {
                "small": small_total,
                "medium": medium_total,
                "large": large_total,
                "total": len(all_bbox_sizes),
            }
            combined["bbox_size_pct"] = {
                "small": 100.0 * small_total / len(all_bbox_sizes),
                "medium": 100.0 * medium_total / len(all_bbox_sizes),
                "large": 100.0 * large_total / len(all_bbox_sizes),
            }

        print("\n" + "=" * 70)
        print("CLASS IMBALANCE SUMMARY")
        print("=" * 70)
        print(f"  Total images (train+val): {num_images}")
        print(f"  Total objects:            {total_objects}")
        print(f"  Median class count:       {median_count:.0f}")
        print(f"  Undersample cap (1.5x):   {undersample_cap}")
        print("\n  Class weights (for weighted loss):")
        for cls in CLASSES:
            print(f"    {cls:<20s}: {class_weights[cls]:.4f}")

    output_path = args.output
    with open(output_path, "wb") as f:
        pickle.dump(combined, f)
    print(f"\nSaved analysis to: {output_path}")


if __name__ == "__main__":
    main()
