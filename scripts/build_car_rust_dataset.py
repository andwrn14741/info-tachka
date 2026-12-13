# -*- coding: utf-8 -*-
"""
Псевдо-разметка images_sorted под дообучение YOLO (1 класс: body_rust).

Запуск из корня проекта:
    python scripts/build_car_rust_dataset.py
    python scripts/build_car_rust_dataset.py --source path/to/photos

Создаёт datasets/car_rust/{images,labels}/{train,val} и data.yaml.
Проверьте val в datasets/car_rust/review_report.txt и поправьте labels вручную при необходимости.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from damage_analysis import _rust_color_score_rgb, is_likely_interior  # noqa: E402

DATASET_ROOT = os.path.join(BASE, "datasets", "car_rust")
DEFAULT_SOURCE = os.path.join(BASE, "images_sorted")
VAL_RATIO = 0.2
RUST_SCORE = 0.018
MIN_BOX_AREA = 0.002


def _masks_to_yolo_boxes(mask, img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    try:
        import cv2
    except ImportError:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = (bw * bh) / max(1, img_w * img_h)
        if area < MIN_BOX_AREA:
            continue
        cx = (x + bw / 2) / img_w
        cy = (y + bh / 2) / img_h
        nw = bw / img_w
        nh = bh / img_h
        boxes.append((cx, cy, nw, nh))
    return boxes


def pseudo_labels(path: str) -> tuple[list[tuple[float, float, float, float]], str]:
    from PIL import Image
    import numpy as np

    import cv2

    rgb = np.array(Image.open(path).convert("RGB"))
    if is_likely_interior(rgb):
        return [], "interior"
    score = _rust_color_score_rgb(rgb)
    if score < RUST_SCORE:
        return [], "no_rust"
    h, w = rgb.shape[:2]
    roi = rgb[int(h * 0.12):, :, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 45, 35), (22, 255, 230))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, __import__("numpy").ones((5, 5), np.uint8))
    # сдвиг y обратно на полный кадр
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[int(h * 0.12):, :] = mask
    boxes = _masks_to_yolo_boxes(full_mask, w, h)
    return boxes, "rust" if boxes else "weak"


def main() -> int:
    parser = argparse.ArgumentParser(description="Псевдо-разметка фото для YOLO body_rust")
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--out", default=DATASET_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.isdir(args.source):
        print(f"Нет папки: {args.source}")
        return 1

    files = sorted(
        f for f in os.listdir(args.source)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".avif"))
    )
    if not files:
        print("Нет изображений")
        return 1

    random.seed(args.seed)
    random.shuffle(files)
    val_n = max(1, int(len(files) * VAL_RATIO))
    val_set = set(files[:val_n])

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    report_lines = ["# Псевдо-разметка body_rust", ""]
    counts = {"rust": 0, "no_rust": 0, "interior": 0, "weak": 0}

    for name in files:
        src = os.path.join(args.source, name)
        split = "val" if name in val_set else "train"
        stem, _ = os.path.splitext(name)
        img_dst = os.path.join(args.out, "images", split, f"{stem}.jpg")
        lbl_dst = os.path.join(args.out, "labels", split, f"{stem}.txt")

        from PIL import Image
        Image.open(src).convert("RGB").save(img_dst, quality=92)

        boxes, kind = pseudo_labels(src)
        counts[kind] = counts.get(kind, 0) + 1
        with open(lbl_dst, "w", encoding="utf-8") as handle:
            for cx, cy, nw, nh in boxes:
                handle.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
        report_lines.append(f"{split}\t{kind}\t{len(boxes)} boxes\t{name}")

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as handle:
        handle.write(
            f"path: {args.out.replace(os.sep, '/')}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: body_rust\n"
        )
    review = os.path.join(args.out, "review_report.txt")
    with open(review, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))
        handle.write(f"\n\nСтатистика: {counts}\n")

    print(f"Готово: {len(files)} фото → {args.out}")
    print(counts)
    print(f"Отчёт: {review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())