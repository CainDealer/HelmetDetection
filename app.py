import base64
import os
from collections import Counter
from modules.image_processing import preprocess_image

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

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
                "STT": d.get("id", i),
                "Nhãn": d["label"],
                "Độ tin cậy": round(float(d["confidence"]), 3),
                "Độ tin cậy (%)": f"{float(d['confidence']) * 100:.1f}%",
                "BBox (x1,y1,x2,y2)": str(d["bbox"]),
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
        value=0.45,
        step=0.05,
        help="Chỉ giữ lại các đối tượng có độ tin cậy lớn hơn ngưỡng này.",
    )
    box_thickness = st.slider(
        "Độ dày viền BBox (px)",
        min_value=1.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
        format="%.1f",
        help="Chỉnh độ mảnh/đậm của viền Bounding Box (1.0 – 2.0, bước 0.1).",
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
        result_img, detections, counts = predict(
            model, image_bgr, conf_threshold, box_thickness=box_thickness
        )
except Exception as e:
    st.error(f"Lỗi khi nhận diện: {e}")
    st.stop()


def render_zoomable_image(img_bgr, height=560):
    b64 = base64.b64encode(image_to_png_bytes(img_bgr)).decode("ascii")
    html = f"""
    <style>
      #wrap {{
        position: relative; width: 100%; height: {height}px;
        background: #0f172a; border-radius: 8px; overflow: hidden;
        cursor: grab; border: 1px solid #334155; user-select: none;
      }}
      #wrap:active {{ cursor: grabbing; }}
      #img {{
        position: absolute; top: 0; left: 0; transform-origin: 0 0;
        pointer-events: none; max-width: none;
      }}
      .bar {{
        position: absolute; top: 10px; right: 10px; z-index: 10;
        display: flex; gap: 6px;
      }}
      .btn {{
        background: rgba(15,23,42,0.82); color: #f8fafc;
        border: 1px solid #64748b; border-radius: 6px;
        padding: 4px 10px; font-size: 12px; cursor: pointer;
      }}
      .btn:hover {{ background: #1d4ed8; }}
      #hint {{
        position: absolute; bottom: 8px; left: 10px; z-index: 10;
        background: rgba(15,23,42,0.75); color: #e2e8f0;
        font-size: 11px; padding: 3px 8px; border-radius: 4px;
      }}
    </style>
    <div id="wrap">
      <div class="bar">
        <button class="btn" id="bReset">Reset (Fit)</button>
        <button class="btn" id="bFull">Fullscreen</button>
      </div>
      <div id="hint">Lăn chuột để Zoom (0.5×–8×) • Kéo chuột để di chuyển • Zoom: <span id="zLbl">100%</span></div>
      <img id="img" src="data:image/png;base64,{b64}" />
    </div>
    <script>
      const wrap = document.getElementById('wrap');
      const img = document.getElementById('img');
      const zLbl = document.getElementById('zLbl');
      let scale = 1, tx = 0, ty = 0, drag = false, sx = 0, sy = 0;

      function apply() {{
        img.style.transform = `translate(${{tx}}px, ${{ty}}px) scale(${{scale}})`;
        zLbl.textContent = Math.round(scale * 100) + '%';
      }}
      function fit() {{
        if (!img.naturalWidth) return;
        const r = wrap.getBoundingClientRect();
        scale = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
        tx = (r.width - img.naturalWidth * scale) / 2;
        ty = (r.height - img.naturalHeight * scale) / 2;
        apply();
      }}
      img.onload = fit;
      window.addEventListener('resize', fit);
      wrap.addEventListener('wheel', (e) => {{
        e.preventDefault();
        const rect = wrap.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        const ns = Math.max(0.2, Math.min(8.0, scale * factor));
        tx = mx - (mx - tx) * (ns / scale);
        ty = my - (my - ty) * (ns / scale);
        scale = ns;
        apply();
      }}, {{ passive: false }});
      wrap.addEventListener('mousedown', (e) => {{ drag = true; sx = e.clientX - tx; sy = e.clientY - ty; }});
      window.addEventListener('mouseup', () => drag = false);
      window.addEventListener('mousemove', (e) => {{
        if (!drag) return;
        tx = e.clientX - sx; ty = e.clientY - sy; apply();
      }});
      document.getElementById('bReset').onclick = fit;
      const bFull = document.getElementById('bFull');
      function updateFullBtn() {{
        const isFull = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
        bFull.textContent = isFull ? 'Thoát Fullscreen' : 'Fullscreen';
        setTimeout(fit, 50);
      }}
      bFull.onclick = () => {{
        const isFull = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
        if (!isFull) {{
          if (wrap.requestFullscreen) wrap.requestFullscreen();
          else if (wrap.webkitRequestFullscreen) wrap.webkitRequestFullscreen();
        }} else {{
          if (document.exitFullscreen) document.exitFullscreen();
          else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
        }}
      }};
      document.addEventListener('fullscreenchange', updateFullBtn);
      document.addEventListener('webkitfullscreenchange', updateFullBtn);
    </script>
    """
    components.html(html, height=height + 8)


# Chú thích màu BBox & nhãn đặt ngoài ảnh để hình gọn thoáng
st.markdown(
    """
    <div style="display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:8px 12px;
                background:#1e293b; border-radius:8px; margin-bottom:10px; font-size:13px; color:#f8fafc;">
      <b>Chú thích màu BBox:</b>
      <span><span style="display:inline-block;width:12px;height:12px;background:#006eff;border-radius:2px;margin-right:5px;"></span><b>driver</b> (Người lái xe máy)</span>
      <span><span style="display:inline-block;width:12px;height:12px;background:#00c83c;border-radius:2px;margin-right:5px;"></span><b>helmet</b> (Đội mũ bảo hiểm)</span>
      <span><span style="display:inline-block;width:12px;height:12px;background:#ff1428;border-radius:2px;margin-right:5px;"></span><b>no-helmet</b> (Không đội mũ)</span>
      <span><span style="display:inline-block;width:12px;height:12px;background:#ff8c00;border-radius:2px;margin-right:5px;"></span><b>bicyclist</b> (Người đi xe đạp)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Ảnh gốc")
    st.image(image_bgr, channels="BGR", width="stretch")
with col_right:
    st.subheader("Ảnh đã nhận diện (BBox + #STT)")
    st.image(result_img, channels="BGR", width="stretch")

with st.expander("🔍 Xem ảnh kết quả có Zoom bằng lăn chuột / Kéo rê / Fullscreen", expanded=True):
    render_zoomable_image(result_img, height=560)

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
