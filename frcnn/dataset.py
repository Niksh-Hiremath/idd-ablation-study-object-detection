"""
IDD_95kDetection Dataset — PyTorch Dataset class.

Split files (train.txt, val.txt, test.txt) are CSV with two columns:
    img_rel_path,json_rel_path
Both paths are relative to dataset_root. Files have Windows CRLF line endings;
strip() handles that transparently.

Annotation JSON format (one file per image):
    [
      {"name": "car", "bbox": {"xmin": 10, "ymin": 20, "xmax": 100, "ymax": 200}},
      ...
    ]

Directory layout under dataset_root:
    train/leftImg8bit/<session>/<frame>.jpg
    train/labelsJSON/<session>/<frame>.json
    val/leftImg8bit/<session>/<frame>.jpg
    val/Labels_json/<session>/<frame>.json
    train.txt, val.txt, test.txt
"""

import os
import json
from typing import Optional, Callable, List, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from config import DATASET_ROOT, CLASSES, IMAGE_SIZE

# COCO bbox area thresholds (in px²)
COCO_SMALL_THRESHOLD = 32 ** 2   # 1024
COCO_MEDIUM_THRESHOLD = 96 ** 2  # 9216

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def parse_json_annotation(json_path: str) -> dict:
    """Parse an IDD JSON annotation file.

    Returns:
        dict with keys: objects
            objects: list of dicts with class_name, class_idx, bbox (xmin,ymin,xmax,ymax)
    """
    with open(json_path, "r") as f:
        raw = json.load(f)

    objects = []
    for obj in raw:
        class_name = obj.get("name", "")
        if class_name not in CLASS_TO_IDX:
            continue  # silently skip unknown/unused classes (e.g. vehicle fallback, pole)
        bbox = obj["bbox"]
        xmin = float(bbox["xmin"])
        ymin = float(bbox["ymin"])
        xmax = float(bbox["xmax"])
        ymax = float(bbox["ymax"])
        objects.append(
            {
                "class_name": class_name,
                "class_idx": CLASS_TO_IDX[class_name],
                "bbox": (xmin, ymin, xmax, ymax),
            }
        )
    return {"objects": objects}


class IDDDataset(Dataset):
    """PyTorch Dataset for IDD_95kDetection."""

    def __init__(
        self,
        split: str,
        dataset_root: str = DATASET_ROOT,
        transform: Optional[Callable] = None,
        min_bbox_area: float = 1.0,
    ):
        """
        Args:
            split:          'train.txt', 'val.txt', 'test.txt', or direct file path
            dataset_root:   path to IDD_95kDetection/
            transform:      optional callable applied to (image, target)
            min_bbox_area:  discard bboxes with area < this (filters 1-pixel artifacts)
        """
        self.dataset_root = dataset_root
        self.transform = transform
        self.min_bbox_area = min_bbox_area

        if os.path.isabs(split) and os.path.isfile(split):
            split_file = split
        else:
            # Prefer dataset_root/split over CWD/split to avoid picking up
            # stale local copies of the split files.
            candidate = os.path.join(dataset_root, os.path.basename(split))
            if os.path.isfile(candidate):
                split_file = candidate
            elif os.path.isfile(split):
                split_file = split
            else:
                raise FileNotFoundError(
                    f"Split file not found: tried {candidate} and {split}"
                )

        self.split_file = split_file
        self.split_name = os.path.splitext(os.path.basename(split_file))[0]

        # Each entry is (img_rel_path, json_rel_path); strip() removes CRLF
        self.entries = []
        with open(split_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",", 1)
                if len(parts) != 2:
                    continue
                self.entries.append((parts[0].strip(), parts[1].strip()))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, dict]:
        img_rel, json_rel = self.entries[index]
        img_path = os.path.join(self.dataset_root, img_rel)
        json_path = os.path.join(self.dataset_root, json_rel)

        from PIL import Image
        img = Image.open(img_path).convert("RGB")

        ann = parse_json_annotation(json_path)

        boxes = []
        labels = []
        for obj in ann["objects"]:
            xmin, ymin, xmax, ymax = obj["bbox"]
            area = (xmax - xmin) * (ymax - ymin)
            if area < self.min_bbox_area:
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(obj["class_idx"] + 1)  # 1-indexed: Faster R-CNN reserves 0 for background

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
            "orig_size": torch.tensor([img.width, img.height]),
        }

        if self.transform:
            img, target = self.transform(img, target)

        return img, target


# ------------------------------------------------------------------
# Composable transform helpers (used by transforms.py and train.py)
# ------------------------------------------------------------------

class Compose:
    """Compose multiple image-target transforms."""

    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, img, target):
        for t in self.transforms:
            img, target = t(img, target)
        return img, target


class ToTensor:
    """Convert PIL image to torch.Tensor [C, H, W] in [0, 1]."""

    def __call__(self, img, target):
        img = T.functional.to_tensor(img)
        return img, target


class Normalize:
    """Normalize with ImageNet stats."""

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    def __call__(self, img, target):
        img = T.functional.normalize(img, mean=self.mean, std=self.std)
        return img, target
