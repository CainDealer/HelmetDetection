"""Evaluation & model selection script for Helmet Detection YOLO experiments.
Compares Baseline vs Tuned runs on the held-out Test split, exports the winning
weights to models/best.pt, and generates comparison & diagnostic charts.
"""
import json
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from ultralytics import YOLO


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = REPO_ROOT / "dataset" / "data.yaml"
RUNS_DIR = REPO_ROOT / "training" / "runs"
MODELS_DIR = REPO_ROOT / "models"
CHARTS_DIR = REPO_ROOT / "training" / "charts"


def evaluate_experiments(exp_names=("exp1_yolov8n_sgd", "exp2_yolo11n_adamw")):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        dcfg = yaml.safe_load(f)
    if str(dcfg.get("path", "")) != str(DATA_YAML.resolve().parent):
        dcfg["path"] = str(DATA_YAML.resolve().parent)
        with open(DATA_YAML, "w", encoding="utf-8") as f:
            yaml.safe_dump(dcfg, f, sort_keys=False, allow_unicode=True)

    summary_rows = []
    best_score = -1.0
    best_exp = None

    for name in exp_names:
        weights_path = RUNS_DIR / name / "weights" / "best.pt"
        if not weights_path.exists():
            print(f"[WARN] Missing weights for {name}: {weights_path}")
            continue

        model = YOLO(str(weights_path))
        args_yaml = RUNS_DIR / name / "args.yaml"
        eval_imgsz = 320
        if args_yaml.exists():
            with open(args_yaml, "r", encoding="utf-8") as af:
                eval_imgsz = int(yaml.safe_load(af).get("imgsz", 320))
        val_dir = RUNS_DIR / f"test_eval_{name}"
        metrics = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=eval_imgsz,
            project=str(RUNS_DIR),
            name=f"test_eval_{name}",
            exist_ok=True,
            plots=True,
            verbose=False,
        )

        mp = float(metrics.box.mp)
        mr = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0

        per_class = {}
        for idx, cname in metrics.names.items():
            p_c, r_c, ap50_c, ap_c = metrics.box.class_result(idx)
            per_class[cname] = {
                "precision": round(float(p_c), 4),
                "recall": round(float(r_c), 4),
                "mAP50": round(float(ap50_c), 4),
                "mAP50_95": round(float(ap_c), 4),
            }

        row = {
            "experiment": name,
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1_score": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "per_class": per_class,
            "weights_path": str(weights_path),
            "test_eval_dir": str(val_dir),
        }
        summary_rows.append(row)

        if map50 > best_score:
            best_score = map50
            best_exp = row

    if best_exp is not None:
        shutil.copy2(best_exp["weights_path"], MODELS_DIR / "best.pt")
        print(f"[INFO] Selected best model: {best_exp['experiment']} (mAP@50={best_exp['mAP50']}) -> {MODELS_DIR / 'best.pt'}")

    with open(CHARTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"experiments": summary_rows, "selected_best": best_exp}, f, indent=2, ensure_ascii=False)

    plot_training_comparison(exp_names)
    return summary_rows, best_exp


def plot_training_comparison(exp_names):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = ["#2563EB", "#10B981"]

    for idx, name in enumerate(exp_names):
        csv_path = RUNS_DIR / name / "results.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        c = colors[idx % len(colors)]

        axes[0].plot(df["epoch"], df["train/box_loss"] + df["train/cls_loss"], marker="o", label=f"{name} (Train)", color=c)
        axes[0].plot(df["epoch"], df["val/box_loss"] + df["val/cls_loss"], marker="x", linestyle="--", label=f"{name} (Val)", color=c, alpha=0.75)

        axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], marker="o", label=name, color=c, linewidth=2)
        axes[2].plot(df["epoch"], df["metrics/precision(B)"], marker="s", label=f"{name} P", color=c)
        axes[2].plot(df["epoch"], df["metrics/recall(B)"], marker="^", linestyle="--", label=f"{name} R", color=c, alpha=0.75)

    axes[0].set_title("Total Loss (Box + Cls) theo Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation mAP@50 theo Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@50")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Precision & Recall theo Epoch", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0, 1.0)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_img = CHARTS_DIR / "experiments_comparison.png"
    plt.savefig(out_img, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved comparison chart to {out_img}")


if __name__ == "__main__":
    evaluate_experiments()
