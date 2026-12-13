# -*- coding: utf-8 -*-
"""
Честный сплит датасета car_rust по МАШИНАМ (объявлениям), а не по кадрам.

Зачем: в datasets/car_rust_hitl все кадры лежат и в train, и в val (HITL_VAL_ALL),
поэтому val mAP ~0.98 — это запоминание. Здесь каждый автомобиль целиком попадает
либо в train, либо в val, поэтому метрики на val честные.

Сборка аддитивная: исходный datasets/car_rust_hitl не меняется.

  python scripts/build_group_split.py --val-groups 10 --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "datasets", "car_rust_hitl")
DST = os.path.join(BASE, "datasets", "car_rust_groupsplit")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".avif")


def group_of(stem: str) -> str:
    """card_20261109_021445_0003_06 -> 20261109_021445_0003 (одно объявление = одна машина)."""
    m = re.match(r"card_(\d{8})_(\d{6})_(\d+)_", stem)
    return f"{m.group(1)}_{m.group(2)}_{m.group(3)}" if m else f"__{stem}"


def find_image(stem: str, split: str) -> str | None:
    for ext in IMG_EXTS:
        p = os.path.join(SRC, "images", split, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-groups", type=int, default=10, help="сколько машин отдать в val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dst", default=DST)
    args = ap.parse_args()

    src_lab = os.path.join(SRC, "labels", "train")
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(src_lab) if f.endswith(".txt"))
    groups: dict[str, list[str]] = {}
    for stem in stems:
        groups.setdefault(group_of(stem), []).append(stem)

    keys = sorted(groups)
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    val_keys = set(keys[: max(1, args.val_groups)])
    if len(val_keys) >= len(keys):
        print("ОШИБКА: в val уходят все машины")
        return 1

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = os.path.join(args.dst, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    stats = {"train": [0, 0], "val": [0, 0]}  # [кадров, боксов]
    for key in keys:
        split = "val" if key in val_keys else "train"
        for stem in groups[key]:
            img = find_image(stem, "train")
            if img is None:
                continue
            shutil.copy2(img, os.path.join(args.dst, "images", split, stem + ".jpg"))
            src = os.path.join(src_lab, stem + ".txt")
            text = open(src, encoding="utf-8").read() if os.path.isfile(src) else ""
            with open(os.path.join(args.dst, "labels", split, stem + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(text)
            stats[split][0] += 1
            stats[split][1] += sum(1 for ln in text.splitlines() if ln.strip())

    with open(os.path.join(args.dst, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(
            f"path: {args.dst}\n"
            "train: images/train\n"
            "val: images/val\n"
            "nc: 1\n"
            "names:\n"
            "  0: body_rust\n"
        )

    print(f"машин всего: {len(keys)}; в val: {len(val_keys)}, в train: {len(keys) - len(val_keys)}")
    print(f"кадров/боксов: train {stats['train'][0]}/{stats['train'][1]}, val {stats['val'][0]}/{stats['val'][1]}")
    print("val-машины:", ", ".join(sorted(val_keys)))
    print("датасет:", args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
