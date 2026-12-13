# -*- coding: utf-8 -*-
"""
УСТАРЕЛО. Правило отбора здесь неверное: негативом считается любой кадр, который
отсекает should_skip_rust_frame. Замеры 09.12.2026: так были отобраны 100 из 100
файлов, из них минимум 8 — обычные кузовные кадры, а 14 имеют уверенные детекции
модели (до 0.91). Такие «негативы» учат модель не видеть ржавчину.

Используйте scripts/mine_hard_negatives.py (правило «ошибка модели + предохранитель
по скору»). Этот файл оставлен для истории и требует явного --legacy.

Собирает hard negatives для дообучения (пустые .txt): салон, шина, кадры с типичными FP.

  python scripts/import_hitl_hard_negatives.py --limit 150
  python scripts/import_hitl_hard_negatives.py --source datasets/car_rust_hitl/negatives_inbox --limit 50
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

from rust_hitl_core import HITL_NEGATIVES_INBOX, IMAGES_4K, IMAGE_EXTS, list_image_paths
from rust_infer_filters import should_skip_rust_frame

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def _read_rgb(path: str):
    from PIL import Image
    import numpy as np

    return np.array(Image.open(path).convert("RGB"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Импорт hard negatives в negatives_inbox")
    parser.add_argument("--source", default=IMAGES_4K, help="Папка с фото (по умолчанию images_4k$)")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weights",
        default=os.path.join(BASE, "car_rust_hitl.pt"),
        help="Веса для отбора «шумных» кадров",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="подтвердить осознанное использование устаревшего правила отбора",
    )
    args = parser.parse_args()

    if not args.legacy:
        print("Скрипт устарел: правило отбора даёт мусор в негативах (см. docstring).")
        print("Используйте:  python scripts/mine_hard_negatives.py --limit 120")
        print("Осознанно повторить старое поведение: добавить --legacy")
        return 1

    os.makedirs(HITL_NEGATIVES_INBOX, exist_ok=True)
    existing = {
        os.path.splitext(n)[0]
        for n in os.listdir(HITL_NEGATIVES_INBOX)
        if os.path.splitext(n)[1].lower() in IMAGE_EXTS
    }

    paths = list_image_paths(args.source)
    if not paths:
        print(f"Нет изображений в {args.source}")
        return 1

    random.seed(args.seed)
    random.shuffle(paths)

    model = None
    if YOLO is not None and os.path.isfile(args.weights):
        model = YOLO(args.weights)

    picked = 0
    scanned = 0
    for path in paths:
        if picked >= args.limit:
            break
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in existing:
            continue
        scanned += 1
        try:
            rgb = _read_rgb(path)
        except OSError:
            continue

        reason = ""
        if should_skip_rust_frame(rgb):
            reason = "skip_frame"
        elif model is not None:
            from rust_infer_filters import extract_filtered_detections, hitl_confidence_floor

            results = model.predict(
                rgb, conf=0.06, iou=0.58, max_det=40, imgsz=960, verbose=False,
            )
            if results:
                det = getattr(results[0], "boxes", None)
                raw_n = len(det) if det is not None else 0
                floor = hitl_confidence_floor(0.10, 0.12)
                filt = extract_filtered_detections(
                    results[0], rgb, min_score=floor, max_det=28,
                )
                if raw_n >= 8 and len(filt) == 0:
                    reason = "fp_filtered_all"
                elif raw_n >= 15 and len(filt) <= 2:
                    reason = "fp_mostly_noise"

        if not reason:
            continue

        dst = os.path.join(HITL_NEGATIVES_INBOX, f"{stem}.jpg")
        try:
            shutil.copy2(path, dst)
        except OSError:
            continue
        existing.add(stem)
        picked += 1
        if picked <= 8 or picked % 25 == 0:
            print(f"  + {stem} ({reason})")

    print(f"Готово: {picked} файлов в {HITL_NEGATIVES_INBOX} (просмотрено {scanned})")
    print("Дальше: в студии «Собрать car_rust_hitl» — negatives подтянутся в train с пустыми метками.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())