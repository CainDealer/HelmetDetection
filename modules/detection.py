"""YOLO model loading, inference, bounding-box rendering, and statistics (4 classes)."""
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# 4 classes matching Roboflow v18 dataset & models/best.pt
CLASS_NAMES = ("bicyclist", "driver", "helmet", "no-helmet")

CLASS_DISPLAY_VI: Dict[str, str] = {
    "bicyclist": "Người đi xe đạp",
    "driver": "Người lái xe máy",
    "helmet": "Đội mũ bảo hiểm",
    "no-helmet": "Không đội mũ bảo hiểm",
}

# BGR colors for OpenCV drawing
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "bicyclist": (0, 165, 255),   # Orange
    "driver": (235, 99, 37),      # Royal Blue
    "helmet": (129, 185, 16),     # Emerald Green
    "no-helmet": (72, 29, 225),   # Crimson Red
}


def load_model(model_path: str) -> YOLO:
    """Load trained YOLO weights from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy trọng số mô hình tại: {model_path}")
    return YOLO(model_path)


def _draw_box(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    color: Tuple[int, int, int],
    use_vi_label: bool = False,
) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    disp = CLASS_DISPLAY_VI.get(label, label) if use_vi_label else label
    # Note: OpenCV putText only renders ASCII cleanly, so box text uses English label
    text = f"{label} {confidence * 100:.1f}%"
    if use_vi_label:
        text = f"{label} ({confidence * 100:.1f}%)"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top_y = max(th + baseline + 6, y1)
    cv2.rectangle(canvas, (x1, top_y - th - baseline - 6), (x1 + tw + 8, top_y), color, -1)
    cv2.putText(canvas, text, (x1 + 4, top_y - baseline - 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def predict(
    model: YOLO,
    img_bgr: np.ndarray,
    conf_threshold: float = 0.35,
    imgsz: int = 640,
    selected_classes: Optional[Sequence[str]] = None,
    use_vi_label: bool = False,
) -> Tuple[np.ndarray, List[Dict], Dict[str, int], float]:
    """Run YOLO inference on a BGR image and return annotated image, detections, counts, and latency (ms)."""
    allowed = set(selected_classes) if selected_classes is not None else None

    t0 = time.perf_counter()
    result = model.predict(img_bgr, conf=conf_threshold, imgsz=imgsz, verbose=False)[0]
    inference_ms = (time.perf_counter() - t0) * 1000.0

    annotated = img_bgr.copy()
    detections: List[Dict] = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = str(result.names[cls_id])
        if allowed is not None and label not in allowed:
            continue

        conf = float(box.conf[0])
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        color = CLASS_COLORS_BGR.get(label, (200, 200, 200))
        _draw_box(annotated, (x1, y1, x2, y2), label, conf, color, use_vi_label=use_vi_label)

        detections.append(
            {
                "label": label,
                "label_vi": CLASS_DISPLAY_VI.get(label, label),
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            }
        )

    counts = dict(Counter(d["label"] for d in detections))
    return annotated, detections, counts, round(inference_ms, 1)


def summarize_detections(counts: Dict[str, int]) -> Dict[str, Optional[float]]:
    """Compute high-level statistics including helmet compliance rate."""
    helmet_cnt = int(counts.get("helmet", 0))
    no_helmet_cnt = int(counts.get("no-helmet", 0))
    driver_cnt = int(counts.get("driver", 0))
    bicyclist_cnt = int(counts.get("bicyclist", 0))
    total = int(sum(counts.values()))
    helmet_total = helmet_cnt + no_helmet_cnt
    compliance_rate = round(100.0 * helmet_cnt / helmet_total, 1) if helmet_total > 0 else None

    return {
        "total": total,
        "helmet": helmet_cnt,
        "no-helmet": no_helmet_cnt,
        "driver": driver_cnt,
        "bicyclist": bicyclist_cnt,
        "compliance_rate": compliance_rate,
    }
