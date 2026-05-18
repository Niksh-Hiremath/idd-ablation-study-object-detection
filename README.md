# IDD Ablation Study: Object Detection on Indian Traffic

**Data-Centric Preprocessing for Object Detection in Unstructured Indian Road Scenarios**

![Pipeline](assets/pipeline.jpeg)

## Abstract

Object detection on Indian roads presents unique challenges that Western-validated datasets and preprocessing pipelines do not adequately address. This project systematically evaluates whether standard data-centric preprocessing techniques — specifically selective augmentation strategies and multi-scale resolution handling — actually improve detection performance when applied to the IDD-95k dataset, which reflects the real heterogeneity of Indian traffic: autorickshaws, two-wheelers, dense crowds, and irregular lane behavior across roughly 75,000 images spanning 11 object classes.

Three architectures are compared under controlled configurations: YOLOv11s and YOLOv26s (single-stage, COCO-pretrained) and Faster R-CNN with ResNet-50-FPN backbone (two-stage, COCO-pretrained). Each runs under a strict no-augmentation baseline, a selective pixel-level augmentation configuration (HSV jitter, scale, translate — no spatial transforms), and a small object handling configuration that increases input resolution to 1280px (YOLO) or tunes multi-scale anchors and RPN (FRCNN). All evaluation uses pycocotools uniformly, computing mAP@0.5, mAP@0.5:0.95, AP by object size, per-class AP, and a custom COCO-style confusion matrix with background class.

Empirical results show that multi-scale resolution handling is the single most impactful preprocessing change — yielding +60% AP_S improvement on YOLOv26s and enabling it to tie with Faster R-CNN at 0.666 mAP@0.5 — while selective pixel-level augmentation provides +10–15% mAP gains for YOLO models over baseline. Faster R-CNN baselines are already competitive without augmentation, and the strongest gains come from small object handling rather than augmentation. Class-level analysis reveals that ego vehicle detection strongly favors two-stage architectures, while traffic light, traffic sign, and bicycle remain the most challenging classes across all configurations. These findings confirm that data-centric preprocessing techniques generalize beyond Western benchmarks to Indian road conditions, providing an empirical basis for their adoption in ADAS and traffic monitoring pipelines deployed in India.

## Architectures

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
