"""
Configuration for Faster R-CNN training on IDD Detection.

Each model variant is defined as a named config dict with feature flags:
  augmentation:       bool  — apply data augmentation
  small_bbox:         bool  — multi-scale training + small-object RPN tweaks
  class_imbalance:    bool  — conservative undersampling + class-weighted loss

Training invocation:
    python train.py --model model_00_baseline [--resume]

Config dependencies:
  class_imbalance models (M3, M5, M6, M7) require dataset_analysis.pkl
  to exist in the working directory. Run analyze_dataset.py first.
"""

import os
from pathlib import Path

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
DATASET_ROOT = "/workspace/IDD_95kDetection"

# ------------------------------------------------------------------
# Classes — 11 IDD detection classes (matches yolo_dataset.yaml)
# ------------------------------------------------------------------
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
NUM_CLASSES = len(CLASSES)  # 11

# ------------------------------------------------------------------
# Hyperparameters — shared across all models
# ------------------------------------------------------------------
IMAGE_SIZE = (
    1920,
    1080,
)  # dominant native resolution (variable: 1920×1080, 1280×964, 1280×720)
# Model internal resize — passed to fasterrcnn_resnet50_fpn(min_size, max_size)
# 1024/1600 gives ~1600×900 from 1920×1080: good balance for small-object IDD data
IMAGE_MIN_SIZE = 1024
IMAGE_MAX_SIZE = 1600
BATCH_SIZE = 2  # safe default for Faster R-CNN at 1024×1600 on a single GPU;
# override via --batch-size on the command line
NUM_WORKERS = 4
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
NUM_EPOCHS = 20
ROI_BATCH_SIZE = 512

# ------------------------------------------------------------------
# Model configs — 8 ablation variants
# ------------------------------------------------------------------
MODEL_CONFIGS = {
    "model_00_baseline": {
        "name": "Baseline (no augmentation, no small-bbox handling, no imbalance handling)",
        "augmentation": False,
        "small_bbox": False,
        "class_imbalance": False,
    },
    "model_01_augmentation": {
        "name": "Baseline + Augmentation",
        "augmentation": True,
        "small_bbox": False,
        "class_imbalance": False,
    },
    "model_02_small_bbox": {
        "name": "Baseline + Small Bbox Handling",
        "augmentation": False,
        "small_bbox": True,
        "class_imbalance": False,
    },
    "model_03_imbalance": {
        "name": "Baseline + Class Imbalance Handling",
        "augmentation": False,
        "small_bbox": False,
        "class_imbalance": True,
    },
    "model_04_aug_small_bbox": {
        "name": "Baseline + Augmentation + Small Bbox",
        "augmentation": True,
        "small_bbox": True,
        "class_imbalance": False,
    },
    "model_05_aug_imbalance": {
        "name": "Baseline + Augmentation + Class Imbalance",
        "augmentation": True,
        "small_bbox": False,
        "class_imbalance": True,
    },
    "model_06_small_bbox_imbalance": {
        "name": "Baseline + Small Bbox + Class Imbalance",
        "augmentation": False,
        "small_bbox": True,
        "class_imbalance": True,
    },
    "model_07_aug_small_bbox_imbalance": {
        "name": "Baseline + Augmentation + Small Bbox + Class Imbalance (Full)",
        "augmentation": True,
        "small_bbox": True,
        "class_imbalance": True,
    },
}

# Verify all 8 models are present
assert len(MODEL_CONFIGS) == 8, f"Expected 8 model configs, got {len(MODEL_CONFIGS)}"


def get_model_config(model_name: str) -> dict:
    """Return the config dict for a named model, raising KeyError if unknown."""
    if model_name not in MODEL_CONFIGS:
        raise KeyError(
            f"Unknown model '{model_name}'. Available: {list(MODEL_CONFIGS.keys())}"
        )
    return MODEL_CONFIGS[model_name]


def get_results_dir(model_name: str) -> Path:
    """Return Path to the results directory for a model."""
    base = Path(__file__).parent
    results = base / model_name / "results"
    results.mkdir(parents=True, exist_ok=True)
    return results


def get_checkpoint_dir(model_name: str) -> Path:
    """Return Path to the checkpoint directory for a model."""
    base = Path(__file__).parent
    ckpt = base / model_name / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    return ckpt
