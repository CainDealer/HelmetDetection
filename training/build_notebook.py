"""Generate a portable, path-independent final report Jupyter Notebook
with rich Image & Bounding-Box EDA, Model Training Comparison, and Test Evaluation.
"""
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUT_NB = BASE_DIR / "jupyter_notebook" / "Helmet_Detection_YOLO_Pipeline.ipynb"


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


cells = [
    md_cell("""# TRƯỜNG ĐẠI HỌC SƯ PHẠM KỸ THUẬT TP. HỒ CHÍ MINH (HCMUTE)
## Khoa Công nghệ Thông tin - Bộ môn Trí tuệ Nhân tạo - Khóa 2024 – 2028
### ĐỒ ÁN CUỐI KỲ MÔN XỬ LÝ ẢNH SỐ

* **Đề tài:** Xây dựng hệ thống phát hiện người điều khiển xe máy không đội mũ bảo hiểm từ hình ảnh
* **Nhóm thực hiện:** Nhóm 22
  * **24110257 – Trần Vũ Anh Khoa** *(Phụ trách: Dataset Roboflow, Làm sạch nhãn, Chia Train/Val/Test, Huấn luyện & Tối ưu YOLO, Đánh giá `best.pt`)*
  * **24110025 – Nguyễn Tuấn Khang** *(Phụ trách: OpenCV, Tiền xử lý ảnh, Kết nối mô hình & Báo cáo)*
  * **24110026 – Đào Gia Khiêm** *(Phụ trách: Giao diện Streamlit, Kiểm thử ứng dụng & Slide)*
* **Repository:** `https://github.com/CainDealer/HelmetDetection.git`
  * Nhánh code & mô hình: `feat/dataset-yolo-training`
  * Nhánh dữ liệu thô bất biến: `dataset/raw-roboflow-v10`

---

### Mục lục thực hiện (Quy trình chuẩn Khoa học Dữ liệu & Thị giác Máy tính)
* **PHẦN 0:** Khởi tạo môi trường chuẩn Portable (Zero hardcoded local path) & Đặt vấn đề
* **PHẦN 1:** Thu thập dữ liệu từ GitHub Raw Branch & Kiểm toán dữ liệu thô (Data Audit)
* **PHẦN 2:** Làm sạch nhãn dữ liệu & Phân tích khám phá chuyên sâu (Deep Image & BBox EDA)
* **PHẦN 3:** Chia tập Train/Valid/Test phân tầng & Cấu hình `data.yaml`
* **PHẦN 4:** Huấn luyện mô hình YOLO & Tối ưu siêu tham số (Baseline vs Tuned + Colab GPU Ready)
* **PHẦN 5:** Đánh giá Precision, Recall, mAP trên tập Test & Phân tích trực quan
* **PHẦN 6:** Lựa chọn `best.pt`, Kết luận & Hướng phát triển"""),

    md_cell("""---
## PHẦN 0: Khởi tạo môi trường chuẩn Portable & Đặt vấn đề

Toàn bộ đường dẫn trong Notebook được **tự động dò tìm tương đối** từ thư mục làm việc hiện tại (`Path.cwd()`) và kết nối trực tiếp tới nhánh dữ liệu thô trên GitHub (`dataset/raw-roboflow-v10`), hoàn toàn **không phụ thuộc đường dẫn local cố định** nên có thể chạy trên bất kỳ máy nào hoặc Google Colab."""),

    code_cell("""import collections
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from ultralytics import YOLO

plt.style.use("seaborn-v0_8-whitegrid")


def find_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    for base in [cwd, *cwd.parents]:
        if (base / "HelmetDetection" / "dataset" / "data.yaml").exists():
            return base / "HelmetDetection"
        if (base / "dataset" / "data.yaml").exists() and (base / "models").exists():
            return base
    raise FileNotFoundError("Không tìm thấy thư mục repo HelmetDetection.")


REPO_ROOT = find_repo_root()
DATASET_DIR = REPO_ROOT / "dataset"
RUNS_DIR = REPO_ROOT / "training" / "runs"
CHARTS_DIR = REPO_ROOT / "training" / "charts"
BEST_MODEL_PATH = REPO_ROOT / "models" / "best.pt"

# Nhánh lưu trữ dữ liệu thô bất biến trên GitHub (kèm mirror dự phòng)
GITHUB_RAW_ZIP_URL = "https://github.com/CainDealer/HelmetDetection/raw/dataset/raw-roboflow-v10/roboflow_helmet.zip"
HF_MIRROR_ZIP_URL = "https://huggingface.co/datasets/harijawahar/Helmet_Detection/resolve/main/helmet%20detection%20dataset.v10i.coco%20(3).zip"
LOCAL_RAW_DIR = REPO_ROOT.parent / "raw_dataset" / "extracted"

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"PyTorch: {torch.__version__} | Device: {DEVICE}")
print(f"Repo Root (portable): {REPO_ROOT.name} | Best Model: {BEST_MODEL_PATH.exists()}")"""),

    md_cell("""---
## PHẦN 1: Thu thập dữ liệu từ GitHub Raw Branch & Kiểm toán dữ liệu thô (Data Audit)

Dữ liệu thô gốc (**Helmet Detection Dataset v10**, 1.518 ảnh `640×640` định dạng COCO JSON) được đóng băng trên nhánh riêng `dataset/raw-roboflow-v10`.
Hàm bên dưới ưu tiên đọc từ nhánh/mirror GitHub (hoặc cache cục bộ nếu có sẵn) để **kiểm toán dữ liệu thô trước khi làm sạch**."""),

    code_cell("""def load_raw_coco_splits():
    splits_data = {}
    if LOCAL_RAW_DIR.exists():
        for sp in ["train", "valid", "test"]:
            with open(LOCAL_RAW_DIR / sp / "_annotations.coco.json", "r", encoding="utf-8") as f:
                splits_data[sp] = json.load(f)
        return splits_data, "Local raw cache (synced with dataset/raw-roboflow-v10)"

    for url in (GITHUB_RAW_ZIP_URL, HF_MIRROR_ZIP_URL):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                zf = zipfile.ZipFile(io.BytesIO(resp.read()))
                for sp in ["train", "valid", "test"]:
                    with zf.open(f"{sp}/_annotations.coco.json") as f:
                        splits_data[sp] = json.load(f)
                return splits_data, url
        except Exception:
            continue
    raise RuntimeError("Không thể tải dữ liệu thô từ GitHub hoặc mirror.")


raw_splits, raw_source = load_raw_coco_splits()
print(f"Nguồn dữ liệu thô: {raw_source}")

raw_summary = []
raw_noisy_samples = []
for sp, coco in raw_splits.items():
    anns_by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    empty_cnt = sum(1 for im in coco["images"] if not anns_by_img[im["id"]])
    webpage_cnt = sum(1 for im in coco["images"] if im["file_name"].startswith("bike-hekmet_mp4"))
    tiny_cnt = sum(1 for a in coco["annotations"] if a["bbox"][2] * a["bbox"][3] < 100)
    cls_cnt = collections.Counter(a["category_id"] for a in coco["annotations"])
    raw_summary.append({
        "Split gốc": sp,
        "Số ảnh": len(coco["images"]),
        "Ảnh rỗng (0 nhãn)": empty_cnt,
        "Ảnh web nhiễu": webpage_cnt,
        "Box < 100px²": tiny_cnt,
        "Helmet (id=1)": cls_cnt.get(1, 0),
        "NOHelmet (id=2)": cls_cnt.get(2, 0),
        "Tỷ lệ NOHelmet (%)": round(100 * cls_cnt.get(2, 0) / max(1, len(coco["annotations"])), 2),
    })

df_raw = pd.DataFrame(raw_summary)
display(df_raw)"""),

    md_cell("""### Nhận xét 3 lỗi nghiêm trọng của dữ liệu thô:
1. **Nhãn dư thừa (Dummy Supercategory):** File COCO chứa lớp `id=0` tên `'-WithHelmet-WithOutHelmet-'` (0 annotation).
2. **Dữ liệu nhiễu:** Có **125 ảnh rỗng** (ảnh xe đua/phong cảnh không có người đi xe máy), **7 ảnh chụp màn hình trang web bán mũ bảo hiểm** (`bike-hekmet_mp4*`), và **9 bounding box quá nhỏ** (`< 100 px²`).
3. **Lệch phân phối nghiêm trọng (Class Skew):** Tập `valid` gốc chỉ có **8.73%** nhãn `NOHelmet`, `test` gốc có **18.46%**, trong khi `train` là **48.27%**. Điều này làm sai lệch đánh giá mô hình nếu không chia lại phân tầng."""),

    md_cell("""---
## PHẦN 2: Làm sạch nhãn & Phân tích khám phá chuyên sâu (Deep Image & BBox EDA)

Với dữ liệu ảnh phát hiện đối tượng, ngoài đếm số lượng ảnh và lớp, ta thực hiện **phân tích định lượng đa chiều** trên cả 2 tầng:
1. **Đặc trưng mức ảnh (Image-level):** Độ sáng trung bình (Mean Brightness), Độ tương phản (RMS Contrast) và Độ sắc nét (Laplacian Variance) giữa tập `Train / Valid / Test`.
2. **Đặc trưng mức đối tượng (BBox-level):** Phân phối diện tích chuẩn hóa (`w × h`), tỷ lệ khung hình (`w / h`), và **Bản đồ nhiệt vị trí tâm đối tượng (`cx, cy` Spatial Heatmap)**."""),

    code_cell("""clean_rows = []
bbox_records = []
img_stats = []

for sp in ["train", "valid", "test"]:
    img_dir = DATASET_DIR / sp / "images"
    lbl_dir = DATASET_DIR / sp / "labels"
    imgs = sorted(img_dir.glob("*.*"))
    cls_cnt = collections.Counter()

    # Tính đặc trưng chất lượng ảnh (Brightness, Contrast, Sharpness)
    for idx, img_path in enumerate(imgs):
        if idx < 150:  # Lấy mẫu đại diện mỗi split để tính nhanh đặc trưng ảnh
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                img_stats.append({
                    "split": sp,
                    "brightness": float(np.mean(gray)),
                    "contrast": float(np.std(gray)),
                    "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                })

    for lbl_path in lbl_dir.glob("*.txt"):
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if len(ln.strip().split()) == 5]
        for line in lines:
            cid, cx, cy, bw, bh = int(line.split()[0]), *map(float, line.split()[1:])
            cls_cnt[cid] += 1
            bbox_records.append({
                "split": sp,
                "class": "With Helmet" if cid == 0 else "Without Helmet",
                "cx": cx,
                "cy": cy,
                "width": bw,
                "height": bh,
                "area": bw * bh,
                "aspect_ratio": bw / max(1e-6, bh),
            })

    total_b = cls_cnt[0] + cls_cnt[1]
    clean_rows.append({
        "Split mới": sp,
        "Số ảnh": len(imgs),
        "With Helmet (0)": cls_cnt[0],
        "Without Helmet (1)": cls_cnt[1],
        "Tổng BBox": total_b,
        "Tỷ lệ Without Helmet (%)": round(100 * cls_cnt[1] / max(1, total_b), 2),
    })

df_clean = pd.DataFrame(clean_rows)
df_bbox = pd.DataFrame(bbox_records)
df_img = pd.DataFrame(img_stats)

print("=== BẢNG PHÂN PHỐI DỮ LIỆU SAU LÀM SẠCH & CHIA PHÂN TẦNG 70/15/15 ===")
display(df_clean)
print("=== THỐNG KÊ CHẤT LƯỢNG ẢNH (BRIGHTNESS / CONTRAST / SHARPNESS) ===")
display(df_img.groupby("split")[["brightness", "contrast", "sharpness"]].agg(["mean", "std"]).round(2))"""),

    code_cell("""# Biểu đồ 1: Đối chiếu trước & sau làm sạch + Phân tích hình học BBox
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 1. Tỷ lệ NOHelmet trước vs sau
compare_skew = pd.DataFrame({
    "Split": ["train", "valid", "test"],
    "Trước làm sạch (Roboflow gốc)": df_raw["Tỷ lệ NOHelmet (%)"].values,
    "Sau làm sạch (Phân tầng 70/15/15)": df_clean["Tỷ lệ Without Helmet (%)"].values,
})
compare_skew.set_index("Split").plot(kind="bar", ax=axes[0, 0], color=["#94A3B8", "#2563EB"], rot=0)
axes[0, 0].set_title("Cân bằng lớp Without Helmet: Trước vs Sau", fontweight="bold")
axes[0, 0].set_ylabel("Tỷ lệ (%)")
axes[0, 0].set_ylim(0, 60)

# 2. Phân phối diện tích BBox
sns.histplot(data=df_bbox, x="area", hue="class", bins=30, kde=True, ax=axes[0, 1], palette=["#2563EB", "#E11D48"])
axes[0, 1].set_title("Phân phối diện tích chuẩn hóa BBox (w × h)", fontweight="bold")

# 3. Bản đồ nhiệt vị trí tâm đối tượng (Spatial Heatmap)
sns.kdeplot(data=df_bbox, x="cx", y="cy", fill=True, cmap="YlOrRd", levels=15, ax=axes[0, 2])
axes[0, 2].set_xlim(0, 1); axes[0, 2].set_ylim(1, 0)
axes[0, 2].set_title("Bản đồ nhiệt vị trí tâm đối tượng (cx, cy)", fontweight="bold")

# 4. Độ sáng ảnh theo Split
sns.boxplot(data=df_img, x="split", y="brightness", ax=axes[1, 0], palette="Blues")
axes[1, 0].set_title("Phân phối Độ sáng ảnh (Mean Brightness)", fontweight="bold")

# 5. Độ tương phản ảnh theo Split
sns.boxplot(data=df_img, x="split", y="contrast", ax=axes[1, 1], palette="Greens")
axes[1, 1].set_title("Phân phối Độ tương phản (RMS Contrast)", fontweight="bold")

# 6. Tỷ lệ khung hình BBox (Aspect Ratio w/h)
sns.histplot(data=df_bbox[df_bbox["aspect_ratio"] < 3.0], x="aspect_ratio", hue="class", bins=25, kde=True, ax=axes[1, 2], palette=["#2563EB", "#E11D48"])
axes[1, 2].set_title("Phân phối tỷ lệ khung hình BBox (Width / Height)", fontweight="bold")

plt.tight_layout()
plt.show()"""),

    md_cell("""### Trực quan hóa mẫu ảnh & Bounding Box sau chuẩn hóa
Kiểm tra trực tiếp ảnh trong tập `train` sau khi chuẩn hóa nhãn (`0: With Helmet` màu xanh, `1: Without Helmet` màu đỏ)."""),

    code_cell("""sample_imgs = sorted((DATASET_DIR / "train" / "images").glob("*.jpg"))[:4]
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
palette = {0: (37, 99, 235), 1: (225, 29, 72)}
names_map = {0: "With Helmet", 1: "Without Helmet"}

for ax, img_path in zip(axes, sample_imgs):
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape
    lbl_path = DATASET_DIR / "train" / "labels" / f"{img_path.stem}.txt"
    if lbl_path.exists():
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                cid, cx, cy, bw, bh = map(float, line.strip().split())
                cid = int(cid)
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                color = palette[cid]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img, names_map[cid], (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(img_path.name[:18] + "...", fontsize=9)

plt.tight_layout()
plt.show()"""),

    md_cell("""---
## PHẦN 3: Cấu hình `data.yaml` (Portable Path)

Tệp `dataset/data.yaml` dùng `path: .` để tương thích với mọi máy tính mà không cần sửa đường dẫn tuyệt đối."""),

    code_cell("""with open(DATASET_DIR / "data.yaml", "r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)
print(yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True))"""),

    md_cell("""---
## PHẦN 4: Huấn luyện mô hình YOLO & Tối ưu siêu tham số

Nhóm thực hiện đối chứng 2 cấu hình:
1. **Thí nghiệm 1 (Baseline - `exp1_yolov8n_sgd`):** `YOLOv8n` (3.13M params fused), `imgsz=320`, `epochs=6`, `SGD (lr0=0.01)`.
2. **Thí nghiệm 2 (Tối ưu - `exp2_yolo11n_adamw`):** `YOLO11n` (2.60M params fused), `imgsz=320`, `epochs=8`, `AdamW (lr0=0.003)`, `cos_lr=True`.

> Cờ `RUN_TRAINING = False` mặc định nạp log `results.csv` đã huấn luyện thực tế để chạy nhanh Notebook; khi chạy trên **Google Colab GPU** chỉ cần đặt `RUN_TRAINING = True`."""),

    code_cell("""RUN_TRAINING = False

if RUN_TRAINING:
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(DATASET_DIR / "data.yaml"),
        epochs=50 if torch.cuda.is_available() else 8,
        imgsz=640 if torch.cuda.is_available() else 320,
        batch=16,
        lr0=0.003,
        optimizer="AdamW",
        cos_lr=True,
        device=DEVICE,
        project=str(RUNS_DIR),
        name="exp2_yolo11n_adamw",
        exist_ok=True,
    )

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
colors = {"exp1_yolov8n_sgd": "#2563EB", "exp2_yolo11n_adamw": "#10B981"}

for exp_name, color in colors.items():
    df_res = pd.read_csv(RUNS_DIR / exp_name / "results.csv")
    df_res.columns = [c.strip() for c in df_res.columns]
    axes[0].plot(df_res["epoch"], df_res["train/box_loss"] + df_res["train/cls_loss"], marker="o", label=f"{exp_name} (Train)", color=color)
    axes[0].plot(df_res["epoch"], df_res["val/box_loss"] + df_res["val/cls_loss"], marker="x", linestyle="--", label=f"{exp_name} (Val)", color=color, alpha=0.75)
    axes[1].plot(df_res["epoch"], df_res["metrics/mAP50(B)"], marker="o", linewidth=2, label=exp_name, color=color)
    axes[2].plot(df_res["epoch"], df_res["metrics/precision(B)"], marker="s", label=f"{exp_name} P", color=color)
    axes[2].plot(df_res["epoch"], df_res["metrics/recall(B)"], marker="^", linestyle="--", label=f"{exp_name} R", color=color, alpha=0.75)

axes[0].set_title("Total Loss (Box + Cls) theo Epoch", fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(fontsize=8)
axes[1].set_title("Validation mAP@50 theo Epoch", fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("mAP@50"); axes[1].set_ylim(0, 1.0); axes[1].legend(fontsize=8)
axes[2].set_title("Validation Precision & Recall", fontweight="bold")
axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score"); axes[2].set_ylim(0, 1.0); axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()"""),

    md_cell("""---
## PHẦN 5: Đánh giá Precision, Recall, mAP trên tập Test & Phân tích trực quan

Đánh giá khách quan cả 2 mô hình trên tập **Test độc lập (208 ảnh, 286 đối tượng)**, đối chiếu theo từng lớp và trực quan hóa dự đoán thực tế."""),

    code_cell("""with open(CHARTS_DIR / "evaluation_summary.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

rows_overall = []
rows_per_class = []
for exp in eval_data["experiments"]:
    rows_overall.append({
        "Thí nghiệm": exp["experiment"],
        "Precision": exp["precision"],
        "Recall": exp["recall"],
        "F1-Score": exp["f1_score"],
        "mAP@50": exp["mAP50"],
        "mAP@50-95": exp["mAP50_95"],
    })
    for cname, m in exp["per_class"].items():
        rows_per_class.append({
            "Thí nghiệm": exp["experiment"],
            "Lớp": cname,
            "Precision": m["precision"],
            "Recall": m["recall"],
            "mAP@50": m["mAP50"],
            "mAP@50-95": m["mAP50_95"],
        })

df_overall = pd.DataFrame(rows_overall)
df_cls = pd.DataFrame(rows_per_class)
print("=== BẢNG ĐỐI SÁNH TỔNG THỂ TRÊN TẬP TEST ===")
display(df_overall)
print("=== BẢNG CHI TIẾT THEO TỪNG LỚP ===")
display(df_cls)

# Biểu đồ cột so sánh 4 chỉ số chính trên tập Test
fig, ax = plt.subplots(figsize=(9, 4.2))
df_overall.set_index("Thí nghiệm")[["Precision", "Recall", "F1-Score", "mAP@50"]].plot(
    kind="bar", ax=ax, color=["#2563EB", "#F59E0B", "#10B981", "#8B5CF6"], rot=0
)
ax.set_title("So sánh hiệu năng trên tập Test (208 ảnh)", fontweight="bold")
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
plt.tight_layout()
plt.show()"""),

    code_cell("""# Trực quan hóa dự đoán thực tế bằng models/best.pt trên tập Test
best_model = YOLO(str(BEST_MODEL_PATH))
test_imgs = sorted((DATASET_DIR / "test" / "images").glob("*.jpg"))[:4]
preds = best_model.predict(source=[str(p) for p in test_imgs], imgsz=320, conf=0.35, device=DEVICE, verbose=False)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, res in zip(axes, preds):
    plotted = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    ax.imshow(plotted)
    ax.axis("off")
    ax.set_title(f"Phát hiện: {len(res.boxes)} đối tượng", fontsize=10)

plt.tight_layout()
plt.show()"""),

    md_cell("""---
## PHẦN 6: Lựa chọn `best.pt`, Kết luận & Hướng phát triển

1. **Lựa chọn mô hình tối ưu:** `exp2_yolo11n_adamw` (`YOLO11n` + `AdamW` + `Cosine LR`) được chọn làm **`models/best.pt`** (5.5 MB, suy luận CPU `48.0 ms/ảnh`), đạt **Precision = 0.8358**, **Recall = 0.6516**, **F1-Score = 0.7323**, **mAP@50 = 0.7670** (lớp `Without Helmet` đạt **mAP@50 = 0.8395**).
2. **Tính tái lập & Portable:** Toàn bộ dữ liệu thô được lưu bất biến trên nhánh `dataset/raw-roboflow-v10`, kịch bản chuẩn hóa dữ liệu (`prepare_dataset.py`), huấn luyện (`train.py`) và đánh giá (`evaluate.py`) dùng đường dẫn tương đối, sẵn sàng chạy trên cả CPU cục bộ lẫn Google Colab GPU."""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (xulyanh)",
            "language": "python",
            "name": "xulyanh",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.18",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_NB.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"[INFO] Generated portable notebook at {OUT_NB}")
