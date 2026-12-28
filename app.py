import os
import io
from collections import Counter
from modules.image_processing import preprocess_image

import cv2
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join("models", "best.pt")
MAX_FILE_MB = 10
ALLOWED_TYPES = ["jpg", "jpeg", "png"]


try:
    from modules.image_processing import read_image
    from modules.detection import load_model, predict

    USING_FALLBACK = False
except ImportError:
    USING_FALLBACK = True

    def read_image(uploaded_file):
        data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Không đọc được ảnh (file hỏng hoặc sai định dạng).")
        return img



    def load_model(model_path):
        from ultralytics import YOLO

        return YOLO(model_path)

    def predict(model, img_bgr, conf_threshold):
        result = model.predict(img_bgr, conf=conf_threshold, verbose=False)[0]
        annotated = result.plot()
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": result.names[cls_id],
                    "confidence": float(box.conf[0]),
                    "bbox": (x1, y1, x2, y2),
                }
            )
        counts = dict(Counter(d["label"] for d in detections))
        return annotated, detections, counts


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO...")
def get_model(model_path):
    return load_model(model_path)


def image_to_png_bytes(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Không mã hóa được ảnh kết quả.")
    return buf.tobytes()


def detections_to_dataframe(detections):
    rows = []
    for i, d in enumerate(detections, start=1):
        rows.append(
            {
                "STT": i,
                "Nhãn": d["label"],
                "Độ tin cậy": round(float(d["confidence"]), 3),
                "Độ tin cậy (%)": f"{float(d['confidence']) * 100:.1f}%",
            }
        )
    return pd.DataFrame(rows)


st.set_page_config(
    page_title="Helmet Detection",
    page_icon="",
    layout="wide",
)

st.title("Nhận diện mũ bảo hiểm bằng YOLO")
st.caption("Tải ảnh lên để hệ thống phát hiện người có đội hoặc không đội mũ bảo hiểm.")


with st.sidebar:
    st.header("Cài đặt")
    use_clahe = st.checkbox("Tăng tương phản bằng CLAHE", value=False)
    conf_threshold = st.slider(
        "Ngưỡng độ tin cậy (confidence)",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Chỉ giữ lại các đối tượng có độ tin cậy lớn hơn ngưỡng này.",
    )
    st.markdown("---")
    st.markdown("**Hướng dẫn**")
    st.markdown(
        "1. Tải ảnh (JPG, JPEG, PNG)\n"
        "2. Chỉnh ngưỡng confidence nếu cần\n"
        "3. Xem kết quả và tải ảnh về"
    )
    if USING_FALLBACK:
        st.warning(
            "Chưa tìm thấy thư mục `modules/`, đang dùng code dự phòng trong app.py."
        )


if not os.path.exists(MODEL_PATH):
    st.error(
        f"Không tìm thấy file mô hình `{MODEL_PATH}`. "
        "Hãy đặt file best.pt (do Khoa huấn luyện) vào thư mục models/."
    )
    st.stop()


uploaded = st.file_uploader("Chọn ảnh để nhận diện", type=ALLOWED_TYPES)

if uploaded is None:
    st.info("Hãy tải một ảnh lên để bắt đầu")
    st.stop()


size_mb = uploaded.size / (1024 * 1024)
if size_mb > MAX_FILE_MB:
    st.error(f"Ảnh quá lớn ({size_mb:.1f} MB). Giới hạn là {MAX_FILE_MB} MB.")
    st.stop()


try:
    image_bgr = read_image(uploaded)
    image_bgr = preprocess_image(image_bgr, apply_clahe=use_clahe)
except Exception as e:
    st.error(f"Không đọc được ảnh: {e}")
    st.stop()


try:
    model = get_model(MODEL_PATH)
except Exception as e:
    st.error(f"Không nạp được mô hình: {e}")
    st.stop()


try:
    with st.spinner("Đang nhận diện..."):
        result_img, detections, counts = predict(model, image_bgr, conf_threshold)
except Exception as e:
    st.error(f"Lỗi khi nhận diện: {e}")
    st.stop()


col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Ảnh gốc")
    st.image(image_bgr, channels="BGR", width="stretch")
with col_right:
    st.subheader("Ảnh đã nhận diện")
    st.image(result_img, channels="BGR", width="stretch")

st.markdown("---")


st.subheader("Thống kê")
total = len(detections)
if total == 0:
    st.warning(
        "Không phát hiện được đối tượng nào. "
        "Thử giảm ngưỡng confidence hoặc dùng ảnh rõ hơn."
    )
else:
    metric_cols = st.columns(len(counts) + 1)
    metric_cols[0].metric("Tổng số đối tượng", total)
    for col, (label, n) in zip(metric_cols[1:], counts.items()):
        col.metric(label, n)


    st.subheader("Chi tiết từng đối tượng")
    df = detections_to_dataframe(detections)
    st.dataframe(df, width="stretch", hide_index=True)


st.markdown("---")
base_name = os.path.splitext(uploaded.name)[0]
st.download_button(
    label="Tải ảnh kết quả",
    data=image_to_png_bytes(result_img),
    file_name=f"{base_name}_ketqua.png",
    mime="image/png",
)
