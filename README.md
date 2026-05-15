# IDD Ablation Study: Object Detection on Indian Traffic

**Data-Centric Training Strategies for Robust Object Detection in Unstructured Indian Traffic Environments**

![Pipeline](assets/pipeline.jpeg)

## Project Overview

Object detection on Indian roads presents unique challenges that Western validated datasets and preprocessing pipelines do not adequately address. This project systematically evaluates whether standard data side techniques, including augmentation strategies and small object handling, actually improve detection performance when applied to the IDD-95k dataset, which reflects the real heterogeneity of Indian traffic: autorickshaws, two-wheelers, dense crowds, and irregular lane behavior across roughly 75,000 images spanning 11 object classes.

Three architectures are compared under controlled configurations:

- **YOLOv11s** and **YOLOv26s** (single-stage, COCO-pretrained)

- **Faster R-CNN** with ResNet-50-FPN backbone (two-stage, COCO-pretrained)

## Training Configurations

| Configuration | Description |
|---------------|-------------|
| **Baseline** | No augmentation |
| **Full Augmentation** | Mosaic, Mixup, HSV shifts, geometric shear, AutoContrast, Gaussian noise |
| **Small Object Handling** | Multi-scale training for small objects |

## Evaluation Metrics

- mAP@0.5, mAP@0.5:0.95
- AP by object size (small/medium/large)
- Per-class AP
- COCO-style confusion matrix with background class

## Requirements

```bash
pip install -r requirements.txt
```
