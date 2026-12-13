# -*- coding: utf-8 -*-
"""
Чистый майнинг hard negatives (шаг 1).

Почему переписан: старый scripts/import_hitl_hard_negatives.py считал негативом
любой кадр, который отсекает should_skip_rust_frame. Замеры показали, что так были
отобраны 100 из 100 файлов, при этом минимум 8 — обычные кузовные кадры, а 14 имеют
уверенные детекции модели (до 0.91). Такие «негативы» учат модель не видеть ржавчину.

Новое правило — только реальные ошибки модели + жёсткий предохранитель:
  1) кадр не размечен вручную и не в датасете;
  2) модель (conf=0.10, без постфильтров) дала >= --min-raw боксов, а постфильтры
     оставили 0..2 — то есть шум, который нужно подавить;
  3) ПРЕДОХРАНИТЕЛЬ: если лучший сырой скор >= --keep-score, кадр не берём —
     скорее всего там настоящая ржавчина;
  4) кадры салона/шины берём только когда постфильтры дали 0 боксов;
  5) не больше --per-car кадров с одной машины.

  # 1) аудит старых негативов (показать, что выбросить)
  python scripts/mine_hard_negatives.py --audit

  # 2) аудит с переносом мусора в negatives_rejected
  python scripts/mine_hard_negatives.py --audit --apply

  # 3) набрать новые чистые негативы из пула 4K
  python scripts/mine_hard_negatives.py --limit 120 --scan-limit 1200
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from rust_hitl_core import (  # noqa: E402
    HITL_NEGATIVES_INBOX,
    HITL_ROOT,
    IMAGES_4K,
    IMAGE_EXTS,
    MANUAL_LABELS,
    list_image_paths,
)
from rust_infer_filters import (  # noqa: E402
    extract_filtered_detections,
    hitl_confidence_floor,
    is_likely_interior,
    is_likely_tire_closeup,
)

DEFAULT_OUT = os.path.join(HITL_ROOT, "negatives_clean")
REJECT_DIR = os.path.join(HITL_ROOT, "negatives_rejected")
REVIEW_DIR = os.path.join(HITL_ROOT, "negatives_review")


def group_of(name: str) -> str:
    m = re.match(r"card_(\d{8})_(\d{6})_(\d+)_", os.path.basename(name))
    return f"{m.group(1)}_{m.group(2)}_{m.group(3)}" if m else os.path.basename(name)


def read_rgb(path: str):
    import numpy as np
    from PIL import Image

    return np.array(Image.open(path).convert("RGB"))


def labeled_stems() -> set[str]:
    out = set()
    for d in (MANUAL_LABELS, os.path.join(HITL_ROOT, "images", "train")):
        if os.path.isdir(d):
            out |= {os.path.splitext(f)[0] for f in os.listdir(d)}
    return out


def raw_and_filtered(model, rgb, conf: float = 0.10, imgsz: int = 960):
    results = model.predict(rgb, conf=conf, iou=0.58, max_det=60, imgsz=imgsz, verbose=False)
    if not results:
        return 0, 0, 0.0
    det = getattr(results[0], "boxes", None)
    raw_n = len(det) if det is not None else 0
    best = float(det.conf.max()) if raw_n else 0.0
    floor = hitl_confidence_floor(conf, 0.12)
    filt = extract_filtered_detections(results[0], rgb, min_score=floor, max_det=28)
    return raw_n, len(filt), best


def rust_color_score(rgb) -> float:
    """
    Доля ржаво-коричневых пикселей в нижней части кадра.

    Важно: считается напрямую (как в damage_analysis._rust_color_score_rgb), но БЕЗ
    раннего выхода на «салоне» — иначе предохранитель был бы пустым для тех самых
    кадров, которые мы проверяем.
    """
    try:
        import cv2
    except ImportError:
        return 0.0
    if rgb is None or rgb.size == 0:
        return 0.0
    h = rgb.shape[0]
    roi = rgb[int(h * 0.15):, :, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array((0, 45, 35)), np.array((22, 255, 230)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return float((mask > 0).mean())


def reject_reason(model, rgb, keep_score: float, hsv_threshold: float) -> str:
    """Пустая строка = кадр годится в негативы."""
    raw_n, filt_n, best = raw_and_filtered(model, rgb)
    if best >= keep_score:
        return f"уверенная детекция {best:.2f}"
    heur = rust_color_score(rgb)
    if heur >= hsv_threshold:
        return f"ржавый оттенок {heur:.4f}"
    if not (is_likely_interior(rgb) or is_likely_tire_closeup(rgb)) and filt_n > 0:
        return f"кузовной кадр с прошедшими фильтр боксами ({filt_n})"
    return ""


def recheck(model, args) -> int:
    """
    Перепроверка уже собранных негативов по всем предохранителям.

    Кадры с уверенной детекцией / прошедшими фильтр боксами — брак (в negatives_rejected).
    Кадры с ржавым оттенком — спорные: это может быть и ржавый кузов (яд для обучения),
    и коричневая кожа/дерево салона (ценный негатив). Их отправляем в negatives_review:
    автоматика не имеет права решать это за человека.
    """
    d = args.out
    if not os.path.isdir(d):
        print(f"нет папки {d}")
        return 0
    files = sorted(
        os.path.join(d, f)
        for f in os.listdir(d)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )
    review, rejected = [], []
    for f in files:
        try:
            rgb = read_rgb(f)
        except OSError:
            continue
        reason = reject_reason(model, rgb, args.keep_score, args.hsv_threshold)
        if not reason:
            continue
        (review if reason.startswith("ржавый оттенок") else rejected).append((os.path.basename(f), reason))
    print(f"проверено {len(files)}: чистых {len(files) - len(review) - len(rejected)}, "
          f"на просмотр {len(review)}, брак {len(rejected)}")
    for name, reason in (rejected + review)[:15]:
        print(f"  - {name}: {reason}")
    if len(review) + len(rejected) > 15:
        print(f"  ... ещё {len(review) + len(rejected) - 15}")
    if args.apply:
        if rejected:
            os.makedirs(REJECT_DIR, exist_ok=True)
            for name, _ in rejected:
                shutil.move(os.path.join(d, name), os.path.join(REJECT_DIR, name))
        if review:
            os.makedirs(REVIEW_DIR, exist_ok=True)
            for name, _ in review:
                shutil.move(os.path.join(d, name), os.path.join(REVIEW_DIR, name))
        print(f"брак -> {REJECT_DIR}; на просмотр -> {REVIEW_DIR}")
    return len(review) + len(rejected)


def audit(model, apply: bool, keep_score: float, hsv_threshold: float) -> int:
    """Проверка уже собранных negatives_inbox: что из них не негатив."""
    if not os.path.isdir(HITL_NEGATIVES_INBOX):
        print("нет папки negatives_inbox")
        return 0
    files = sorted(
        os.path.join(HITL_NEGATIVES_INBOX, f)
        for f in os.listdir(HITL_NEGATIVES_INBOX)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )
    if apply:
        os.makedirs(REJECT_DIR, exist_ok=True)
    bad, good = [], []
    for f in files:
        try:
            rgb = read_rgb(f)
        except OSError:
            continue
        reason = reject_reason(model, rgb, keep_score, hsv_threshold)
        if reason:
            bad.append((os.path.basename(f), reason))
            if apply:
                shutil.move(f, os.path.join(REJECT_DIR, os.path.basename(f)))
        else:
            good.append(os.path.basename(f))
    print(f"проверено {len(files)}: годных {len(good)}, к исключению {len(bad)}")
    for name, reason in bad[:20]:
        print(f"  - {name}: {reason}")
    if len(bad) > 20:
        print(f"  ... ещё {len(bad) - 20}")
    if apply:
        print(f"перенесено в {REJECT_DIR}")
    return len(bad)


def mine(model, args) -> int:
    os.makedirs(args.out, exist_ok=True)
    known = labeled_stems()
    existing = {
        os.path.splitext(f)[0]
        for d in (args.out, HITL_NEGATIVES_INBOX)
        if os.path.isdir(d)
        for f in os.listdir(d)
    }
    paths = [p for p in list_image_paths(args.source) if os.path.splitext(os.path.basename(p))[0] not in known]
    random.Random(args.seed).shuffle(paths)

    per_car: dict[str, int] = {}
    picked = []
    scanned = 0
    for path in paths:
        if len(picked) >= args.limit or scanned >= args.scan_limit:
            break
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in existing:
            continue
        car = group_of(path)
        if per_car.get(car, 0) >= args.per_car:
            continue
        scanned += 1
        try:
            rgb = read_rgb(path)
        except OSError:
            continue
        raw_n, filt_n, best = raw_and_filtered(model, rgb, conf=args.conf, imgsz=args.imgsz)
        if best >= args.keep_score:
            continue  # предохранитель: вероятная настоящая ржавчина
        heur = rust_color_score(rgb)
        if heur >= args.hsv_threshold:
            continue  # предохранитель: ржавый оттенок — кадр не должен быть пустым
        reason = ""
        if raw_n >= args.min_raw and filt_n == 0:
            reason = "fp_filtered_all"
        elif raw_n >= args.min_raw * 2 and filt_n <= 2:
            reason = "fp_mostly_noise"
        elif (is_likely_interior(rgb) or is_likely_tire_closeup(rgb)) and filt_n == 0:
            reason = "interior_tire"
        if not reason:
            continue
        dst = os.path.join(args.out, stem + ".jpg")
        shutil.copy2(path, dst)
        per_car[car] = per_car.get(car, 0) + 1
        picked.append({"file": stem + ".jpg", "car": car, "reason": reason,
                       "raw": raw_n, "filtered": filt_n, "best_score": round(best, 3),
                       "color_score": round(heur, 4)})

    manifest = os.path.join(args.out, "manifest.json")
    with open(manifest, "w", encoding="utf-8") as fh:
        json.dump(picked, fh, ensure_ascii=False, indent=2)
    by_reason: dict[str, int] = {}
    for row in picked:
        by_reason[row["reason"]] = by_reason.get(row["reason"], 0) + 1
    print(f"набрано {len(picked)} негативов (просмотрено {scanned}) -> {args.out}")
    print("по причинам:", by_reason)
    print("машин:", len(per_car), "| манифест:", manifest)
    return len(picked)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=IMAGES_4K)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--weights", default=os.path.join(BASE, "car_rust_hitl.pt"))
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--scan-limit", type=int, default=1200)
    ap.add_argument("--per-car", type=int, default=2)
    ap.add_argument("--min-raw", type=int, default=8)
    ap.add_argument("--keep-score", type=float, default=0.35, help="выше — считаем, что ржавчина настоящая")
    ap.add_argument("--hsv-threshold", type=float, default=0.012, help="порог ржавого оттенка (как DAMAGE_HSV_THRESHOLD)")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audit", action="store_true", help="проверить существующие negatives_inbox")
    ap.add_argument("--recheck", action="store_true", help="перепроверить уже собранные негативы в --out")
    ap.add_argument("--apply", action="store_true", help="перенести мусор в negatives_rejected")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    if args.audit:
        audit(model, args.apply, args.keep_score, args.hsv_threshold)
        return 0
    if args.recheck:
        recheck(model, args)
        return 0
    mine(model, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
