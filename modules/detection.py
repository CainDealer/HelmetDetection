"""YOLO model loading, Multi-Scale + Tiled/Sliding-Window inference, OpenCV Global NMS,
bold high-contrast BBoxes, and #STT + class + confidence% labels matching the Streamlit table.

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


CLASS_NAMES = ("bicyclist", "driver", "helmet", "no-helmet")

SHORT_LABELS: Dict[str, str] = {
    "bicyclist": "B",
    "driver": "D",
    "helmet": "H",
    "no-helmet": "NH",
}

# High-contrast vivid BGR colors
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "bicyclist": (0, 140, 255),   # Bright Orange
    "driver": (255, 110, 0),      # Vivid Blue
    "helmet": (60, 200, 0),       # Vivid Green
    "no-helmet": (40, 20, 255),   # Vivid Red
}


def load_model(model_path: str) -> YOLO:
    """Load trained YOLO weights from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy trọng số mô hình tại: {model_path}")
    return YOLO(model_path)


def _generate_tiles(w: int, h: int, tile_size: int = 640, overlap: float = 0.30) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping (x0, y0, x1, y1) tiles of size up to tile_size x tile_size."""
    step = max(1, int(tile_size * (1.0 - overlap)))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    ys = list(range(0, max(1, h - tile_size + 1), step))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = sorted(set(xs))
    ys = sorted(set(ys))
    return [(x, y, min(w, x + tile_size), min(h, y + tile_size)) for y in ys for x in xs]


def _draw_rect_fractional(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: float,
) -> None:
    """Draw a rectangle with smooth fractional thickness (e.g. 1.0, 1.1, ..., 2.0)."""
    h_img, w_img = canvas.shape[:2]
    t = max(1.0, float(thickness))
    t_low = int(np.floor(t))
    t_high = int(np.ceil(t))
    frac = t - t_low

    if t_low == t_high or frac < 1e-3:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, t_low)
        return

    pad = t_high + 2
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w_img, x2 + pad + 1), min(h_img, y2 + pad + 1)
    if rx2 <= rx1 or ry2 <= ry1:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, t_low)
        return

    roi = canvas[ry1:ry2, rx1:rx2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1), color, t_high)
    cv2.addWeighted(overlay, frac, roi, 1.0 - frac, 0.0, roi)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, t_low)


def _draw_box_bold(
    canvas: np.ndarray,
    det_id: int,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    color: Tuple[int, int, int],
    font_scale: float,
    line_thickness: float,
) -> None:
    h_img, w_img = canvas.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)

    _draw_rect_fractional(canvas, x1, y1, x2, y2, color, line_thickness)

    short = SHORT_LABELS.get(label, label)
    text = f"#{det_id}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    txt_thick = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, txt_thick)
    pad_x, pad_y = 2, 1
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    # Separate placement: driver/bicyclist bottom-left, helmet/no-helmet top-left
    if label in ("driver", "bicyclist"):
        ty2 = min(h_img - 1, y2 + box_h)
        ty1 = max(0, ty2 - box_h)
    else:
        ty1 = max(0, y1 - box_h)
        ty2 = min(h_img - 1, ty1 + box_h)

    tx1 = max(0, min(w_img - box_w - 1, x1))
    tx2 = min(w_img - 1, tx1 + box_w)

    # Solid high-contrast pill background + thin border
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), color, -1)
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (15, 15, 15), 1)
    cv2.putText(
        canvas,
        text,
        (tx1 + pad_x, max(th + 1, ty2 - baseline - pad_y)),
        font,
        font_scale,
        (255, 255, 255),
        txt_thick,
        cv2.LINE_AA,
    )


def _suppress_merged_drivers(
    detections: List[Dict],
    cover_thresh: float = 0.65,
) -> List[Dict]:
    """Drop any large 'driver' box that contains 2+ smaller 'driver' boxes (merged vehicles)."""
    drop_indices = set()
    driver_indices = [i for i, d in enumerate(detections) if d["label"] == "driver"]

    for i in driver_indices:
        ax1, ay1, ax2, ay2 = detections[i]["bbox"]
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        contained = 0
        for j in driver_indices:
            if i == j:
                continue
            bx1, by1, bx2, by2 = detections[j]["bbox"]
            area_b = max(1, (bx2 - bx1) * (by2 - by1))
            if area_b >= 0.85 * area_a:
                continue
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / area_b >= cover_thresh:
                contained += 1
                if contained >= 2:
                    drop_indices.add(i)
                    break

    return [d for idx, d in enumerate(detections) if idx not in drop_indices]


def predict(
    model: YOLO,
    img_bgr: np.ndarray,
    conf_threshold: float = 0.45,
    imgsz: int = 640,
    tile_overlap: float = 0.30,
    iou_nms: float = 0.45,
    box_thickness: float = 1.0,
) -> Tuple[np.ndarray, List[Dict], Dict[str, int]]:
    """Run Multi-Scale + Tiled YOLO inference with tile-edge, aspect-ratio & merged-box cleanup."""
    h, w = img_bgr.shape[:2]
    # Slightly relax thresholds so close objects occluded/blended with cars & small helmets aren't missed
    head_conf = max(0.20, round(conf_threshold - 0.15, 2))
    driver_conf = max(0.25, round(conf_threshold - 0.08, 2))
    run_conf = min(conf_threshold, head_conf, driver_conf)

    all_boxes: List[List[float]] = []
    all_scores: List[float] = []
    all_classes: List[int] = []

    def _collect(
        res,
        offset_x: int = 0,
        offset_y: int = 0,
        tile_bounds: Tuple[int, int, int, int] = None,
    ) -> None:
        margin = 3
        for box in res.boxes:
            cid = int(box.cls[0])
            label = str(model.names[cid])
            conf = float(box.conf[0])
            if label in ("helmet", "no-helmet"):
                min_req = head_conf
            elif label == "driver":
                min_req = driver_conf
            else:
                min_req = conf_threshold
            if conf < min_req:
                continue

            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 2 or bh < 2:
                continue

            # Drop fragments clipped at interior tile boundaries (adjacent overlapping tile sees them whole)
            if tile_bounds is not None:
                tx0, ty0, tx1, ty1 = tile_bounds
                tw, th = tx1 - tx0, ty1 - ty0
                if (
                    (tx0 > 0 and bx1 <= margin)
                    or (ty0 > 0 and by1 <= margin)
                    or (tx1 < w and bx2 >= tw - margin)
                    or (ty1 < h and by2 >= th - margin)
                ):
                    continue

            # Reject extreme vertical/horizontal anomalies for 'driver' (e.g. 2 stacked bikes or bike+car hood)
            if label == "driver":
                ar = bh / max(1.0, bw)
                if ar > 3.3 or ar < 0.45:
                    continue

            all_boxes.append([bx1 + offset_x, by1 + offset_y, bw, bh])
            all_scores.append(conf)
            all_classes.append(cid)

    # Multi-scale full-image passes catch large/close objects even when similar color to background cars
    if max(w, h) <= 800:
        _collect(model.predict(img_bgr, conf=run_conf, imgsz=640, verbose=False)[0])
        _collect(model.predict(img_bgr, conf=run_conf, imgsz=960, verbose=False)[0])
    else:
        _collect(model.predict(img_bgr, conf=run_conf, imgsz=640, verbose=False)[0])
        _collect(model.predict(img_bgr, conf=run_conf, imgsz=960, verbose=False)[0])
        for x0, y0, x1, y1 in _generate_tiles(w, h, tile_size=imgsz, overlap=tile_overlap):
            tile = img_bgr[y0:y1, x0:x1]
            _collect(
                model.predict(tile, conf=run_conf, imgsz=imgsz, verbose=False)[0],
                x0,
                y0,
                tile_bounds=(x0, y0, x1, y1),
            )

    # Class-wise global NMS via OpenCV
    detections: List[Dict] = []
    if all_boxes:
        keep = cv2.dnn.NMSBoxesBatched(all_boxes, all_scores, all_classes, run_conf, iou_nms)
        for i in (keep.flatten() if len(keep) > 0 else []):
            bx, by, bw, bh = all_boxes[i]
            x1, y1 = int(round(bx)), int(round(by))
            x2, y2 = int(round(bx + bw)), int(round(by + bh))
            cid = all_classes[i]
            detections.append(
                {
                    "label": str(model.names[cid]),
                    "confidence": float(all_scores[i]),
                    "bbox": (x1, y1, x2, y2),
                }
            )

    # Remove any remaining container 'driver' box enclosing 2+ individual riders
    detections = _suppress_merged_drivers(detections, cover_thresh=0.65)

    # Sort consistently top-to-bottom, left-to-right so #STT is intuitive to scan!
    detections.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
    for idx, d in enumerate(detections, start=1):
        d["id"] = idx

    # Draw larger boxes first, smaller helmet/no-helmet boxes on top
    draw_order = {"bicyclist": 0, "driver": 1, "helmet": 2, "no-helmet": 3}
    to_draw = sorted(detections, key=lambda d: draw_order.get(d["label"], 0))

    # User-configurable BBox thickness (supports fractional 1.0 - 2.0) & width-proportional crisp font
    line_thickness = max(1.0, float(box_thickness))
    font_scale = max(0.26, min(0.50, w / 2700.0))

    annotated = img_bgr.copy()
    for d in to_draw:
        color = CLASS_COLORS_BGR.get(d["label"], (200, 200, 200))
        _draw_box_bold(
            annotated,
            d["id"],
            d["bbox"],
            d["label"],
            d["confidence"],
            color,
            font_scale,
            line_thickness,
        )

    counts = dict(Counter(d["label"] for d in detections))
    return annotated, detections, counts
