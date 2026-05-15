"""
Data augmentation and transform pipelines for Faster R-CNN on IDD Detection.

Three pipelines are provided:
  - plain_transform:  ToTensor + Normalize only (baseline / M0)
  - aug_transform:    plain_transform + random augmentations (M1, M4, M5, M7)
  - small_bbox_transform: multi-scale training signal (M2, M4, M6, M7)

Each model config in config.py selects one of these via its feature flags.
"""

import random
from typing import Tuple, Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance
import torchvision.transforms as T
import torchvision.transforms.functional as F

from dataset import (
    Compose,
    ToTensor,
    Normalize,
    COCO_SMALL_THRESHOLD,
    COCO_MEDIUM_THRESHOLD,
)

# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------


def _flip_horizontal(img: Image.Image, target: dict) -> Tuple[Image.Image, dict]:
    """Random horizontal flip."""
    if random.random() < 0.5:
        img = F.hflip(img)
        w = img.width
        boxes = target["boxes"].clone()
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]  # swap xmin/xmax
        target = {**target, "boxes": boxes}
    return img, target


def _color_jitter(img: Image.Image, target: dict) -> Tuple[Image.Image, dict]:
    """Random brightness, contrast, saturation, hue jitter."""
    if random.random() < 0.5:
        # Brightness
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(factor)

    if random.random() < 0.5:
        # Contrast
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(factor)

    if random.random() < 0.5:
        # Color (saturation)
        factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(factor)

    return img, target


def _random_scaling(
    img: Image.Image, target: dict, scales: tuple = (0.8, 1.0, 1.2)
) -> Tuple[Image.Image, dict]:
    """Random scale jitter applied to both image and boxes."""
    if random.random() < 0.5:
        scale = random.uniform(*scales)
        w, h = img.size
        new_w, new_h = int(w * scale), int(h * scale)

        img = F.resize(img, (new_h, new_w))

        # Scale boxes
        boxes = target["boxes"].clone()
        boxes *= scale
        # Clip to image bounds
        boxes[:, 0].clamp_(min=0, max=new_w)
        boxes[:, 2].clamp_(min=0, max=new_w)
        boxes[:, 1].clamp_(min=0, max=new_h)
        boxes[:, 3].clamp_(min=0, max=new_h)
        target = {**target, "boxes": boxes}

    return img, target


class RandomGaussianBlur:
    """Random Gaussian blur for robustness to motion blur (dashcam images)."""

    def __init__(self, p: float = 0.3, kernel_size: int = 3):
        self.p = p
        self.kernel_size = kernel_size

    def __call__(self, img, target):
        if random.random() < self.p:
            img = F.gaussian_blur(img, kernel_size=self.kernel_size)
        return img, target


class RandomHorizontalFlip:
    """Random horizontal flip for object detection."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            img = F.hflip(img)
            w = img.width
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target = {**target, "boxes": boxes}
        return img, target


class ColorJitter:
    """Random color jitter (brightness, contrast, saturation)."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            if random.random() < 0.5:
                factor = random.uniform(0.8, 1.2)
                img = ImageEnhance.Brightness(img).enhance(factor)
            if random.random() < 0.5:
                factor = random.uniform(0.8, 1.2)
                img = ImageEnhance.Contrast(img).enhance(factor)
            if random.random() < 0.5:
                factor = random.uniform(0.8, 1.2)
                img = ImageEnhance.Color(img).enhance(factor)
        return img, target


class RandomScale:
    """Random scale jitter for multi-scale-like training."""

    def __init__(self, scales: Tuple[float, ...] = (0.8, 1.0, 1.2), p: float = 0.5):
        self.scales = scales
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            scale = random.uniform(*self.scales)
            w, h = img.size
            new_w, new_h = int(w * scale), int(h * scale)
            img = F.resize(img, (new_h, new_w))
            boxes = target["boxes"].clone()
            boxes *= scale
            boxes[:, 0].clamp_(min=0, max=new_w)
            boxes[:, 2].clamp_(min=0, max=new_w)
            boxes[:, 1].clamp_(min=0, max=new_h)
            boxes[:, 3].clamp_(min=0, max=new_h)
            target = {**target, "boxes": boxes}
        return img, target


class MultiScaleTrain:
    """Multi-scale training: upsample to larger widths to magnify small objects."""

    def __init__(
        self,
        # Bias toward larger scales to magnify small objects.
        # Native IDD width = 1280; go up to 2048 to make small objects visible.
        scales: Tuple[int, ...] = (1280, 1440, 1600, 1800, 2048),
        p: float = 0.75,
    ):
        self.scales = scales
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            original_w = img.width  # always use current width as denominator
            original_h = img.height
            scale = random.choice(self.scales)
            scale_ratio = scale / original_w
            new_h = int(original_h * scale_ratio)
            img = F.resize(img, (new_h, scale))
            boxes = target["boxes"].clone()
            boxes *= scale_ratio
            # No clamp needed — aspect-ratio-preserving resize keeps boxes valid
            target = {**target, "boxes": boxes}
        return img, target


# ------------------------------------------------------------------
# Transform pipelines
# ------------------------------------------------------------------


def get_plain_transform():
    """Baseline pipeline: ToTensor + Normalize only."""
    return Compose([ToTensor(), Normalize()])


def get_aug_transform():
    """Augmentation pipeline: flip + color jitter + scale jitter + gaussian blur."""
    return Compose(
        [
            RandomHorizontalFlip(p=0.5),
            ColorJitter(p=0.5),
            RandomGaussianBlur(p=0.3),
            RandomScale(scales=(0.8, 1.2), p=0.5),
            ToTensor(),
            Normalize(),
        ]
    )


def get_small_bbox_transform():
    """Small-bbox pipeline: plain + multi-scale training.

    Multi-scale training (at random scales: 720, 800, 960, 1088, 1280)
    helps the RPN and ROI head detect small objects better by presenting
    them at varying scales during training.
    """
    return Compose(
        [
            RandomHorizontalFlip(p=0.5),
            MultiScaleTrain(scales=(1280, 1440, 1600, 1800, 2048), p=0.75),
            ToTensor(),
            Normalize(),
        ]
    )


def get_combined_transform(augmentation: bool, small_bbox: bool):
    """Select the right transform pipeline based on model feature flags."""
    if augmentation and small_bbox:
        # NOTE: RandomScale is intentionally excluded — MultiScaleTrain
        # already provides scale variation. Stacking them causes conflicting
        # resizes and incorrect scale_ratio computation in MultiScaleTrain.
        return Compose(
            [
                RandomHorizontalFlip(p=0.5),
                ColorJitter(p=0.5),
                RandomGaussianBlur(p=0.3),
                MultiScaleTrain(scales=(1280, 1440, 1600, 1800, 2048), p=0.75),
                ToTensor(),
                Normalize(),
            ]
        )
    elif augmentation:
        return get_aug_transform()
    elif small_bbox:
        return get_small_bbox_transform()
    else:
        return get_plain_transform()
