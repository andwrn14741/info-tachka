# -*- coding: utf-8 -*-
"""
Дообучение YOLO на datasets/car_rust (после build_car_rust_dataset.py).

    python scripts/train_car_rust_yolo.py
    python scripts/train_car_rust_yolo.py --epochs 40 --base yolo26s.pt
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML = os.path.join(BASE, "datasets", "car_rust", "data.yaml")
DEFAULT_OUT = os.path.join(BASE, "car_rust_local.pt")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_YAML)
    parser.add_argument("--base", default="yolo26s.pt", help="базовые веса Ultralytics (YOLO26)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        print("Сначала: python scripts/build_car_rust_dataset.py")
        return 1

    from ultralytics import YOLO

    model = YOLO(args.base)
    run_name = "car_rust_run"
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=os.path.join(BASE, "runs", "detect"),
        name=run_name,
        exist_ok=True,
        patience=12,
        verbose=True,
    )
    best = os.path.join(BASE, "runs", "detect", run_name, "weights", "best.pt")
    if not os.path.isfile(best):
        print("Обучение завершилось без best.pt")
        return 1
    shutil.copy2(best, args.out)
    print(f"Модель сохранена: {args.out}")
    print("В .env укажите: DAMAGE_MODEL_PATH=car_rust_local.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())