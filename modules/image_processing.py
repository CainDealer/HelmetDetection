"""Image reading, validation, and Digital Image Processing utilities (OpenCV)."""
from typing import Dict, Tuple
import cv2
import numpy as np


def read_image(uploaded_file) -> np.ndarray:
    """Decode an uploaded Streamlit file or file path into a BGR OpenCV image."""
    if isinstance(uploaded_file, (str, bytes)):
        img = cv2.imread(uploaded_file, cv2.IMREAD_COLOR) if isinstance(uploaded_file, str) else cv2.imdecode(np.frombuffer(uploaded_file, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None or img.size == 0:
        raise ValueError("Không đọc được ảnh (tệp bị hỏng hoặc sai định dạng).")
    return img


def validate_image(img_bgr: np.ndarray) -> Dict[str, int]:
    """Validate OpenCV BGR image and return basic metadata."""
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        raise ValueError("Dữ liệu ảnh trống hoặc không hợp lệ.")
    h, w = img_bgr.shape[:2]
    c = img_bgr.shape[2] if img_bgr.ndim == 3 else 1
    if h < 16 or w < 16:
        raise ValueError(f"Kích thước ảnh quá nhỏ ({w}x{h}). Tối thiểu 16x16 pixel.")
    return {"width": int(w), "height": int(h), "channels": int(c)}


def enhance_clahe(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE on the luminance channel (LAB color space) for low-light/high-contrast scenes."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def resize_max_side(img_bgr: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """Resize image preserving aspect ratio only if its largest dimension exceeds max_side."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    scale = max_side / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_image(
    img_bgr: np.ndarray,
    max_side: int = 1280,
    apply_clahe: bool = False,
) -> np.ndarray:
    """Validate, resize large images cleanly, and optionally enhance contrast via CLAHE."""
    validate_image(img_bgr)
    out = resize_max_side(img_bgr, max_side=max_side)
    if apply_clahe:
        out = enhance_clahe(out)
    return out


def encode_image_bytes(img_bgr: np.ndarray, ext: str = ".png") -> bytes:
    """Encode a BGR image into downloadable bytes."""
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise RuntimeError(f"Không thể mã hóa ảnh sang định dạng {ext}.")
    return buf.tobytes()
