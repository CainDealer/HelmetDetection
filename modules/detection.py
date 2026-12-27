"""YOLO model loading, inference, bounding-box rendering, and statistics (4 classes).

Matches the exact interface imported by app.py:
    load_model(model_path) -> YOLO
    predict(model, img_bgr, conf_threshold=0.50) -> (annotated_bgr, detections, counts)
"""
import os
from collections import Counter
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# 4 classes matching Roboflow v18 dataset & models/best.pt
CLASS_NAMES = ("bicyclist", "driver", "helmet", "no-helmet")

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
) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {confidence * 100:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.52, 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top_y = max(th + baseline + 6, y1)
    cv2.rectangle(canvas, (x1, top_y - th - baseline - 6), (x1 + tw + 8, top_y), color, -1)
    cv2.putText(canvas, text, (x1 + 4, top_y - baseline - 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def predict(
    model: YOLO,
    img_bgr: np.ndarray,
    conf_threshold: float = 0.50,
    imgsz: int = 640,
) -> Tuple[np.ndarray, List[Dict], Dict[str, int]]:
    """Run YOLO inference on a BGR image and return (annotated_bgr, detections, counts)."""
    result = model.predict(img_bgr, conf=conf_threshold, imgsz=imgsz, verbose=False)[0]
    annotated = img_bgr.copy()
    detections: List[Dict] = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = str(result.names[cls_id])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        color = CLASS_COLORS_BGR.get(label, (200, 200, 200))
        _draw_box(annotated, (x1, y1, x2, y2), label, conf, color)
        detections.append(
            {
                "label": label,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
            }
        )

    counts = dict(Counter(d["label"] for d in detections))
    return annotated, detections, counts
