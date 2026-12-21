"""Portable dataset preparation script:
1. Uses local raw_dataset if available, otherwise streams/downloads from the
   immutable GitHub raw-dataset branch (with HuggingFace mirror fallback).
2. Audits & cleans Roboflow COCO annotations, remaps classes to 0/1.
3. Performs stratified 70/15/15 Train/Valid/Test split and writes portable data.yaml.
"""
import collections
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dataset"
LOCAL_RAW_CANDIDATES = [
    REPO_ROOT.parent / "raw_dataset" / "extracted",
    REPO_ROOT / "raw_dataset" / "extracted",
]
GITHUB_RAW_ZIP_URL = "https://github.com/CainDealer/HelmetDetection/raw/dataset/raw-roboflow-v10/roboflow_helmet.zip"
HF_MIRROR_ZIP_URL = "https://huggingface.co/datasets/harijawahar/Helmet_Detection/resolve/main/helmet%20detection%20dataset.v10i.coco%20(3).zip"

CLASS_MAP = {1: 0, 2: 1}  # 1: Helmet -> 0: With Helmet, 2: NOHelmet -> 1: Without Helmet
CLASS_NAMES = ["With Helmet", "Without Helmet"]
MIN_BOX_AREA_PX = 100.0
EXCLUDED_PREFIXES = ("bike-hekmet_mp4",)
SEED = 42


def resolve_raw_dir(tmp_dir: Path) -> Path:
    for cand in LOCAL_RAW_CANDIDATES:
        if cand.exists():
            print(f"[INFO] Using local raw dataset: {cand}")
            return cand

    zip_path = tmp_dir / "roboflow_helmet.zip"
    for url in (GITHUB_RAW_ZIP_URL, HF_MIRROR_ZIP_URL):
        try:
            print(f"[INFO] Downloading raw dataset from {url} ...")
            urllib.request.urlretrieve(url, zip_path)
            extract_dir = tmp_dir / "extracted"
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            return extract_dir
        except Exception as exc:
            print(f"[WARN] Failed {url}: {exc}")
    raise RuntimeError("Could not locate or download raw helmet dataset.")


def prepare_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = resolve_raw_dir(Path(tmp))

        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        for split in ("train", "valid", "test"):
            (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
            (OUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

        records = []
        stats = collections.Counter()

        for raw_split in ("train", "valid", "test"):
            ann_path = raw_dir / raw_split / "_annotations.coco.json"
            with open(ann_path, "r", encoding="utf-8") as f:
                coco = json.load(f)

            img_map = {im["id"]: im for im in coco["images"]}
            anns_by_img = collections.defaultdict(list)
            for a in coco["annotations"]:
                anns_by_img[a["image_id"]].append(a)

            for img_id, im in img_map.items():
                fname = im["file_name"]
                stats["raw_images"] += 1

                if fname.startswith(EXCLUDED_PREFIXES):
                    stats["dropped_webpage_screenshots"] += 1
                    continue

                raw_anns = anns_by_img[img_id]
                if not raw_anns:
                    stats["dropped_empty_images"] += 1
                    continue

                img_w, img_h = float(im["width"]), float(im["height"])
                yolo_lines = []
                has_no_helmet = False

                for a in raw_anns:
                    cid = a["category_id"]
                    if cid not in CLASS_MAP:
                        stats["dropped_unknown_class"] += 1
                        continue
                    x, y, w, h = map(float, a["bbox"])
                    if w <= 0 or h <= 0 or (w * h) < MIN_BOX_AREA_PX:
                        stats["dropped_tiny_or_invalid_boxes"] += 1
                        continue

                    new_cid = CLASS_MAP[cid]
                    if new_cid == 1:
                        has_no_helmet = True

                    cx = max(0.0, min(1.0, (x + w / 2.0) / img_w))
                    cy = max(0.0, min(1.0, (y + h / 2.0) / img_h))
                    bw = max(0.0, min(1.0, w / img_w))
                    bh = max(0.0, min(1.0, h / img_h))
                    yolo_lines.append(f"{new_cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                if not yolo_lines:
                    stats["dropped_after_box_filter"] += 1
                    continue

                records.append({
                    "src_img": raw_dir / raw_split / fname,
                    "fname": fname,
                    "yolo_lines": yolo_lines,
                    "strat_label": 1 if has_no_helmet else 0,
                })
                stats["kept_images"] += 1
                stats["kept_boxes"] += len(yolo_lines)

        strat_labels = [r["strat_label"] for r in records]
        train_rec, temp_rec = train_test_split(
            records, test_size=0.30, random_state=SEED, stratify=strat_labels
        )
        temp_strat = [r["strat_label"] for r in temp_rec]
        valid_rec, test_rec = train_test_split(
            temp_rec, test_size=0.50, random_state=SEED, stratify=temp_strat
        )

        split_summary = {}
        for split_name, split_recs in (("train", train_rec), ("valid", valid_rec), ("test", test_rec)):
            cls_cnt = collections.Counter()
            for r in split_recs:
                dst_img = OUT_DIR / split_name / "images" / r["fname"]
                stem = Path(r["fname"]).stem
                dst_lbl = OUT_DIR / split_name / "labels" / f"{stem}.txt"
                shutil.copy2(r["src_img"], dst_img)
                with open(dst_lbl, "w", encoding="utf-8") as f:
                    f.write("\n".join(r["yolo_lines"]) + "\n")
                for line in r["yolo_lines"]:
                    cls_cnt[int(line.split()[0])] += 1
            split_summary[split_name] = {
                "images": len(split_recs),
                "With Helmet (0)": cls_cnt[0],
                "Without Helmet (1)": cls_cnt[1],
            }

        data_yaml = {
            "path": ".",
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": len(CLASS_NAMES),
            "names": CLASS_NAMES,
        }
        with open(OUT_DIR / "data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

        print("=== CLEANING & SPLIT SUMMARY ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        for sp, info in split_summary.items():
            print(f"  Split [{sp}]: {info}")


if __name__ == "__main__":
    prepare_dataset()
