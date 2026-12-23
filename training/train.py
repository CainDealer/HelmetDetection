"""YOLO training & hyperparameter configuration script for Motorcycle Helmet Detection.
Automatically selects CUDA GPU (e.g., Google Colab T4/L4) if available, otherwise runs on CPU.
"""
import argparse
import shutil
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "dataset" / "data.yaml"
RUNS_DIR = REPO_ROOT / "training" / "runs"
MODELS_DIR = REPO_ROOT / "models"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO model for Helmet Detection")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained YOLO weights (e.g. yolov8n.pt, yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--lr0", type=float, default=0.005, help="Initial learning rate")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer (SGD, AdamW, auto)")
    parser.add_argument("--cos-lr", action="store_true", help="Use cosine learning rate scheduler")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--name", type=str, default="exp_yolo", help="Run name")
    parser.add_argument("--export-best", action="store_true", help="Copy best.pt to models/best.pt after training")
    return parser.parse_args()


def ensure_data_yaml_path(data_yaml: Path) -> str:
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds_root = data_yaml.resolve().parent
    if str(cfg.get("path", "")) != str(ds_root):
        cfg["path"] = str(ds_root)
        with open(data_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return str(data_yaml)


def main():
    args = parse_args()
    data_path = ensure_data_yaml_path(Path(args.data))
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device} | Model: {args.model} | imgsz={args.imgsz} | epochs={args.epochs} | opt={args.optimizer} | lr0={args.lr0}")

    model = YOLO(args.model)
    results = model.train(
        data=data_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=args.optimizer,
        cos_lr=args.cos_lr,
        patience=args.patience,
        workers=args.workers,
        device=device,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        seed=42,
        plots=True,
        verbose=True,
    )

    best_weights = RUNS_DIR / args.name / "weights" / "best.pt"
    if args.export_best and best_weights.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, MODELS_DIR / "best.pt")
        print(f"[INFO] Exported best weights to {MODELS_DIR / 'best.pt'}")

    return results


if __name__ == "__main__":
    main()
