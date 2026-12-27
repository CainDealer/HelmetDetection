"""Portable dataset preparation script for Roboflow v18 (4 classes):
1. Uses local raw_dataset zip if present, otherwise streams & reassembles the
   85 MB parts from GitHub branch 'dataset/raw-roboflow-v18'.
2. Audits & cleans COCO annotations, drops dummy supercategory 0, and maps:
   0: bicyclist, 1: driver, 2: helmet, 3: no-helmet.
3. Performs stratified 70/15/15 Train/Valid/Test split and writes data.yaml.
"""
import collections
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "dataset"
LOCAL_RAW_ZIP = REPO_ROOT.parent / "raw_dataset" / "helmet-detection.v18i.coco.zip"
RAW_BRANCH_BASE = "https://github.com/CainDealer/HelmetDetection/raw/dataset/raw-roboflow-v18"

# COCO categories: {1: 'bicyclist', 2: 'driver', 3: 'helmet', 4: 'no-helmet'}
CLASS_MAP = {1: 0, 2: 1, 3: 2, 4: 3}
CLASS_NAMES = ["bicyclist", "driver", "helmet", "no-helmet"]
MIN_BOX_AREA_PX = 64.0
SEED = 42


def resolve_raw_dir(tmp_dir: Path) -> Path:
    if LOCAL_RAW_ZIP.exists():
        zip_path = LOCAL_RAW_ZIP
        print(f"[INFO] Using local raw zip: {zip_path}")
    else:
        zip_path = tmp_dir / "helmet_v18.zip"
        manifest_url = f"{RAW_BRANCH_BASE}/manifest.json"
        print(f"[INFO] Fetching manifest from {manifest_url} ...")
        with urllib.request.urlopen(manifest_url, timeout=30) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        with open(zip_path, "wb") as out_f:
            for pname in manifest["parts"]:
                purl = f"{RAW_BRANCH_BASE}/parts/{pname}"
                print(f"[INFO] Downloading {pname} ...")
                with urllib.request.urlopen(purl, timeout=120) as p_resp:
                    shutil.copyfileobj(p_resp, out_f)

    extract_dir = tmp_dir / "extracted"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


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

        for raw_split in ("train", "valid"):
            ann_path = raw_dir / raw_split / "_annotations.coco.json"
            if not ann_path.exists():
                continue
            with open(ann_path, "r", encoding="utf-8") as f:
                coco = json.load(f)

            img_map = {im["id"]: im for im in coco["images"]}
            anns_by_img = collections.defaultdict(list)
            for a in coco["annotations"]:
                anns_by_img[a["image_id"]].append(a)

            for img_id, im in img_map.items():
                fname = im["file_name"]
                stats["raw_images"] += 1

                raw_anns = anns_by_img[img_id]
                if not raw_anns:
                    stats["dropped_empty_images"] += 1
                    continue

                img_w, img_h = float(im["width"]), float(im["height"])
                yolo_lines = []
                cids_in_img = set()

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
                    cids_in_img.add(new_cid)

                    cx = max(0.0, min(1.0, (x + w / 2.0) / img_w))
                    cy = max(0.0, min(1.0, (y + h / 2.0) / img_h))
                    bw = max(0.0, min(1.0, w / img_w))
                    bh = max(0.0, min(1.0, h / img_h))
                    yolo_lines.append(f"{new_cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                if not yolo_lines:
                    stats["dropped_after_box_filter"] += 1
                    continue

                # Stratify: prioritize rare class bicyclist (0), then no-helmet (3), then others
                if 0 in cids_in_img:
                    strat_label = 0
                elif 3 in cids_in_img:
                    strat_label = 3
                else:
                    strat_label = 1

                records.append({
                    "src_img": raw_dir / raw_split / fname,
                    "fname": f"{raw_split}_{fname}",
                    "yolo_lines": yolo_lines,
                    "strat_label": strat_label,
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
                **{f"{CLASS_NAMES[i]} ({i})": cls_cnt[i] for i in range(len(CLASS_NAMES))},
            }

        data_yaml = {
            "path": str(OUT_DIR.resolve()),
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
