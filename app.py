"""Streamlit Web UI for 4-class Motorcycle Helmet Detection (Nhóm 22 — Xử lý ảnh số)."""
import os
import cv2
import pandas as pd
import streamlit as st

from modules.detection import (
    CLASS_DISPLAY_VI,
    CLASS_NAMES,
    load_model,
    predict,
    summarize_detections,
)
from modules.image_processing import (
    encode_image_bytes,
    preprocess_image,
    read_image,
    validate_image,
)

MODEL_PATH = os.path.join("models", "best.pt")
MAX_FILE_MB = 10
ALLOWED_TYPES = ["jpg", "jpeg", "png"]


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO11n (4 lớp)...")
def get_model(model_path: str):
    return load_model(model_path)


def main():
    st.set_page_config(
        page_title="Helmet Detection — Nhóm 22",
        page_icon="🛵",
        layout="wide",
    )

    st.title("🛵 Hệ thống phát hiện người đi xe máy không đội mũ bảo hiểm")
    st.caption(
        "Đồ án cuối kỳ môn **Xử lý ảnh số** (Nhóm 22 — HCMUTE) • Mô hình **YOLO11n (4 lớp, mAP@50 = 94.27%)**"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Cấu hình nhận diện")
        conf_threshold = st.slider(
            "Ngưỡng độ tin cậy (Confidence)",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
        )
        selected_classes = st.multiselect(
            "Lọc lớp hiển thị",
            options=list(CLASS_NAMES),
            default=list(CLASS_NAMES),
            format_func=lambda k: f"{CLASS_DISPLAY_VI.get(k, k)} ({k})",
        )

        st.divider()
        st.subheader("🖼️ Tiền xử lý ảnh số (OpenCV)")
        apply_clahe = st.checkbox(
            "Cân bằng sáng cục bộ (CLAHE)",
            value=False,
            help="Hữu ích với ảnh chụp ban đêm, ngược sáng hoặc độ tương phản thấp.",
        )
        max_side = st.select_slider(
            "Giới hạn cạnh lớn nhất (px)",
            options=[640, 960, 1280, 1920],
            value=1280,
        )

        st.divider()
        st.markdown("**Danh sách 4 lớp mô hình:**")
        for cname in CLASS_NAMES:
            st.markdown(f"- `{cname}`: {CLASS_DISPLAY_VI[cname]}")

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Không tìm thấy tệp mô hình `{MODEL_PATH}`. "
            "Vui lòng đảm bảo bạn đang chạy `streamlit run app.py` từ thư mục gốc repository."
        )
        st.stop()

    uploaded = st.file_uploader(
        "📤 Tải lên hình ảnh giao thông (JPG, JPEG, PNG — tối đa 10 MB)",
        type=ALLOWED_TYPES,
    )

    if uploaded is None:
        st.info("Hãy tải lên một hình ảnh có người điều khiển xe máy để bắt đầu nhận diện.")
        return

    file_size_mb = len(uploaded.getvalue()) / (1024 * 1024)
    if file_size_mb > MAX_FILE_MB:
        st.error(f"Tệp quá lớn ({file_size_mb:.2f} MB). Giới hạn tối đa là {MAX_FILE_MB} MB.")
        return

    try:
        img_raw = read_image(uploaded)
        meta = validate_image(img_raw)
        img_proc = preprocess_image(img_raw, max_side=max_side, apply_clahe=apply_clahe)
    except ValueError as err:
        st.error(f"Lỗi đọc ảnh: {err}")
        return

    model = get_model(MODEL_PATH)
    with st.spinner("Đang phân tích và nhận diện đối tượng..."):
        annotated_bgr, detections, counts, latency_ms = predict(
            model=model,
            img_bgr=img_proc,
            conf_threshold=conf_threshold,
            imgsz=640,
            selected_classes=selected_classes,
        )

    summary = summarize_detections(counts)

    # Display KPI metrics
    st.subheader("📊 Thống kê kết quả nhận diện")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Tổng đối tượng", summary["total"])
    c2.metric("Đội mũ (helmet)", summary["helmet"])
    c3.metric("Không mũ (no-helmet)", summary["no-helmet"])
    c4.metric("Lái xe (driver)", summary["driver"])
    c5.metric("Xe đạp (bicyclist)", summary["bicyclist"])
    comp_text = f"{summary['compliance_rate']}%" if summary["compliance_rate"] is not None else "N/A"
    c6.metric("Tỷ lệ đội mũ", comp_text)

    if summary["no-helmet"] > 0:
        st.warning(f"Phát hiện **{summary['no-helmet']}** trường hợp **không đội mũ bảo hiểm**!")
    elif summary["helmet"] > 0:
        st.success("Tất cả trường hợp phát hiện đều **đội mũ bảo hiểm**.")

    st.caption(
        f"Kích thước ảnh gốc: `{meta['width']}×{meta['height']}` px • "
        f"Thời gian suy luận: **`{latency_ms} ms`** • "
        f"CLAHE: `{'Bật' if apply_clahe else 'Tắt'}`"
    )

    # Side-by-side images
    col_orig, col_res = st.columns(2)
    with col_orig:
        st.subheader("Ảnh gốc" + (" (đã tiền xử lý CLAHE)" if apply_clahe else ""))
        st.image(cv2.cvtColor(img_proc, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_res:
        st.subheader("Ảnh kết quả nhận diện")
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Export controls
    dl_col1, dl_col2 = st.columns([1, 1])
    with dl_col1:
        png_bytes = encode_image_bytes(annotated_bgr, ext=".png")
        st.download_button(
            label="⬇️ Tải ảnh kết quả (.png)",
            data=png_bytes,
            file_name="helmet_detection_result.png",
            mime="image/png",
            use_container_width=True,
        )

    # Detailed table
    st.subheader("📋 Chi tiết các đối tượng phát hiện")
    if detections:
        df = pd.DataFrame(
            [
                {
                    "STT": i + 1,
                    "Nhãn gốc": d["label"],
                    "Ý nghĩa": d["label_vi"],
                    "Độ tin cậy (%)": round(d["confidence"] * 100.0, 2),
                    "Tọa độ (x1, y1, x2, y2)": str(d["bbox"]),
                }
                for i, d in enumerate(detections)
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        with dl_col2:
            st.download_button(
                label="📄 Tải bảng thống kê (.csv)",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="helmet_detection_stats.csv",
                mime="text/csv",
                use_container_width=True,
            )
    else:
        st.info("Không phát hiện đối tượng nào vượt ngưỡng độ tin cậy hiện tại.")


if __name__ == "__main__":
    main()
