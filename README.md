# IDD Ablation Study: Object Detection on Indian Traffic

**Data-Centric Training Strategies for Robust Object Detection in Unstructured Indian Traffic Environments**

![Pipeline](assets/pipeline.jpeg)

## Project Overview

Object detection on Indian roads presents unique challenges that Western validated datasets and preprocessing pipelines do not adequately address. This project systematically evaluates whether standard data-side techniques, including augmentation strategies and small object handling, actually improve detection performance when applied to the IDD-95k dataset, which reflects the real heterogeneity of Indian traffic: autorickshaws, two-wheelers, dense crowds, and irregular lane behavior across roughly 75,000 images spanning 11 object classes.

Three architectures are compared under controlled configurations:

- **YOLOv11s** and **YOLOv26s** (single-stage, COCO-pretrained)
- **Faster R-CNN** with ResNet-50-FPN backbone (two-stage, COCO-pretrained)

## Training Configurations

| Configuration | Description |
|---------------|-------------|
| **Baseline** | No augmentation |
| **Selective Augmentation** | Pixel-level only (HSV jitter, scale, translate) — no spatial transforms (mosaic, mixup, flip) |
| **Small Object Handling** | Multi-scale training at 1280px (YOLO); multi-scale anchors + RPN tuning (FRCNN) |

## Evaluation Metrics

- mAP@0.5, mAP@0.5:0.95
- AP by object size (AP_S / AP_M / AP_L — COCO area thresholds)
- Per-class AP
- COCO-style confusion matrix with background class

---

## Results

### Best Configuration Per Model

| Model | Config | mAP@0.5 | AP_S |
|---|---|---|---|
| YOLOv26s | small_obj (1280px) | **0.666** | **0.138** |
| YOLOv11s | data_aug / small_obj | 0.623 | 0.115 |
| Faster R-CNN | baseline / small_obj | **0.666** | 0.127 |

### Key Findings

- **Resolution scaling** (640→1280px) yields +60% AP_S improvement on YOLOv26s and is the single most impactful change for small object detection
- **Selective augmentation** gives YOLO models +10–15% mAP@0.5 over baseline without any spatial transforms
- **FRCNN baseline** is already competitive (0.661 mAP@0.5) without augmentation; gains from small bbox handling are marginal
- **Ego vehicle** detection strongly favors FRCNN (~0.91 AP) over YOLO (0.29–0.50)
- **Weakest classes** across all models: bicycle, traffic light, traffic sign

### All Experiment Results

See [RESULTS.md](RESULTS.md) for the full metrics table across all 9 configurations.

## Requirements

```bash
pip install -r requirements.txt
```
