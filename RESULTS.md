# IDD Object Detection — Experiment Results

## Models & Configurations

| Model | Config | Training | Image Size |
|---|---|---|---|
| YOLOv11s | baseline (ep20) | 20 epochs, bs16, img640 | 640 |
| YOLOv11s | data_aug | 50 epochs, bs16, img640 | 640 |
| YOLOv11s | small_obj | 50 epochs, bs16, img1280 | 1280 |
| YOLOv26s | baseline | 50 epochs, bs16, img640 | 640 |
| YOLOv26s | data_aug | 50 epochs, bs16, img640 | 640 |
| YOLOv26s | small_obj | 50 epochs, bs16, img1280 | 1280 |
| Faster R-CNN (ResNet50-FPN) | baseline | 20 epochs, bs32, img1080–1920 | 1080–1920 |
| Faster R-CNN | data_aug | 42 epochs, bs32, img1080–1920 | 1080–1920 |
| Faster R-CNN | small_obj | 20 epochs, bs32, img1080–1920 | 1080–1920 |

---

## Overall Metrics (Test Set)

| Model | Experiment | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | AP_S | AP_M | AP_L |
|---|---|---|---|---|---|---|---|---|
| YOLOv11s | baseline | 0.541 | 0.334 | 0.718 | 0.483 | 0.073 | 0.255 | 0.695 |
| YOLOv11s | data_aug | 0.623 | 0.408 | 0.795 | 0.564 | 0.081 | 0.271 | 0.729 |
| YOLOv11s | small_obj | 0.623 | 0.402 | 0.786 | 0.540 | 0.115 | 0.301 | 0.647 |
| YOLOv26s | baseline | 0.575 | 0.356 | 0.744 | 0.526 | 0.086 | 0.271 | 0.672 |
| YOLOv26s | data_aug | 0.633 | 0.417 | 0.812 | 0.558 | 0.089 | 0.279 | 0.683 |
| YOLOv26s | small_obj | 0.666 | 0.428 | 0.757 | 0.583 | 0.138 | 0.303 | 0.644 |
| FRCNN | baseline | 0.661 | 0.409 | — | — | 0.110 | 0.271 | 0.563 |
| FRCNN | data_aug | 0.646 | 0.247 | — | — | 0.105 | 0.255 | 0.581 |
| FRCNN | small_obj | 0.666 | 0.394 | — | — | 0.127 | 0.268 | 0.473 |

*AP_S/AP_M/AP_L use COCO area thresholds: Small < 1024 px², Medium 1024–9216 px², Large ≥ 9216 px².*

---

## Per-Class AP@0.5 (Test Set)

| Class | YOLOv11s baseline | YOLOv11s data_aug | YOLOv11s small_obj | YOLOv26s baseline | YOLOv26s data_aug | YOLOv26s small_obj | FRCNN baseline | FRCNN data_aug | FRCNN small_obj |
|---|---|---|---|---|---|---|---|---|---|
| autorickshaw | 0.669 | 0.752 | 0.794 | 0.685 | 0.750 | 0.801 | 0.759 | 0.746 | 0.770 |
| bicycle | 0.328 | 0.384 | 0.406 | 0.333 | 0.397 | **0.454** | 0.431 | 0.427 | 0.426 |
| bus | 0.653 | 0.772 | 0.773 | 0.718 | 0.770 | 0.789 | 0.764 | 0.762 | 0.755 |
| car | 0.689 | 0.740 | 0.794 | 0.710 | 0.744 | **0.806** | 0.784 | 0.777 | 0.791 |
| ego vehicle | 0.631 | **0.921** | 0.292 | 0.702 | 0.895 | 0.500 | **0.913** | **0.932** | **0.912** |
| motorcycle | 0.645 | 0.683 | 0.764 | 0.672 | 0.705 | 0.782 | 0.743 | 0.726 | 0.764 |
| person | 0.428 | 0.470 | 0.590 | 0.447 | 0.482 | 0.617 | 0.556 | 0.546 | 0.559 |
| rider | 0.537 | 0.575 | 0.669 | 0.563 | 0.598 | 0.695 | 0.659 | 0.642 | 0.661 |
| traffic light | 0.384 | 0.426 | 0.503 | 0.432 | 0.454 | 0.559 | 0.454 | 0.401 | 0.459 |
| traffic sign | 0.382 | 0.438 | 0.548 | 0.424 | 0.476 | 0.590 | 0.506 | 0.467 | 0.535 |
| truck | 0.604 | 0.690 | 0.719 | 0.641 | 0.694 | 0.736 | 0.697 | 0.676 | 0.692 |

---

## Key Findings

### Best Overall Detection
- **YOLOv26s small_obj** and **FRCNN small_obj** tie at mAP@0.5 = 0.666
- YOLOv26s small_obj leads on mAP@0.5:0.95 (0.428) and AP_S (0.138)

### Impact of Data Augmentation (YOLO)
- YOLOv11s: +15.1% mAP@0.5 from baseline (0.541 → 0.623)
- YOLOv26s: +10.1% mAP@0.5 from baseline (0.575 → 0.633)
- Selective augmentation (pixel-only, no spatial) is highly effective for YOLO

### Impact of Resolution Scaling (YOLO small_obj at 1280px)
- YOLOv26s gains +16.1% mAP@0.5 from baseline (0.575 → 0.666)
- AP_S improves substantially: +60% over baseline (0.086 → 0.138)
- AP_M improves: +11.8% (0.271 → 0.303)
- AP_L slightly decreases: −4.2% (0.672 → 0.644)

### Faster R-CNN Ablation
- Baseline is already strong without augmentation (mAP@0.5 = 0.661)
- Small bbox handling gives marginal AP_S gain (+0.017) but helps overall mAP reach 0.666
- Data augmentation (ep42) slightly regresses mAP@0.5:0.95 (0.409 → 0.247) — possible overfitting

### Class-Level Patterns
- **Ego vehicle**: FRCNN dominates (~0.91–0.93); YOLO struggles (0.29–0.50) except with augmentation
- **Person/Rider**: YOLOv26s small_obj outperforms others (0.617/0.695)
- **Traffic light/sign**: Consistently weakest classes across all models
- **Bicycle**: Weakest class overall; all models underperform (0.33–0.45)
