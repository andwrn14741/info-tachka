# -*- coding: utf-8 -*-
"""Детекция автомобиля (COCO YOLO) — ROI для анализа ржавчины только на кузове."""

from __future__ import annotations

import os
import threading
from typing import Optional

import numpy as np

VEHICLE_CLASS_IDS = frozenset({2, 3, 5, 7})  # car, motorcycle, bus, truck

_detector = None
_detector_path: Optional[str] = None
_detector_lock = threading.Lock()
_detector_error: Optional[str] = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CAR_MODEL = os.path.join(BASE_DIR, "yolo26s.pt")


def car_detect_model_path() -> str:
    raw = os.environ.get("DAMAGE_CAR_DETECT_MODEL", DEFAULT_CAR_MODEL).strip()
    if not os.path.isabs(raw):
        raw = os.path.join(BASE_DIR, raw)
    return raw


def car_detect_enabled() -> bool:
    v = os.environ.get("DAMAGE_CAR_DETECT", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _load_detector():
    global _detector, _detector_path, _detector_error
    path = car_detect_model_path()
    with _detector_lock:
        if _detector is not None and _detector_path == path:
            return _detector
        if not os.path.isfile(path):
            _detector_error = f"нет файла детектора авто: {path}"
            return None
        try:
            from ultralytics import YOLO

            _detector = YOLO(path)
            _detector_path = path
            _detector_error = None
        except Exception as exc:
            _detector_error = str(exc)
            _detector = None
        return _detector


def _conf() -> float:
    try:
        return float(os.environ.get("DAMAGE_CAR_DETECT_CONF", "0.22"))
    except ValueError:
        return 0.22


def _expand_xyxy(
    x1: float, y1: float, x2: float, y2: float, iw: int, ih: int, pad: float,
) -> tuple[int, int, int, int]:
    w, h = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - w * pad))
    y1 = int(max(0, y1 - h * pad * 0.6))
    x2 = int(min(iw, x2 + w * pad))
    y2 = int(min(ih, y2 + h * pad * 0.35))
    if x2 <= x1 + 8:
        x2 = min(iw, x1 + 8)
    if y2 <= y1 + 8:
        y2 = min(ih, y1 + 8)
    return x1, y1, x2, y2


def detect_vehicle_roi(rgb: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Объединённый bbox ТС в координатах полного кадра или None."""
    if rgb is None or rgb.size == 0:
        return None
    if not car_detect_enabled():
        return None
    model = _load_detector()
    if model is None:
        return None
    ih, iw = rgb.shape[:2]
    conf = _conf()
    try:
        results = model.predict(
            rgb,
            conf=conf,
            iou=0.55,
            max_det=8,
            agnostic_nms=True,
            imgsz=((min(960, max(iw, ih)) + 31) // 32) * 32,
            verbose=False,
        )
    except Exception:
        return None
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = []
    for b in results[0].boxes:
        cls_id = int(b.cls.item())
        if cls_id not in VEHICLE_CLASS_IDS:
            continue
        score = float(b.conf.item())
        if score < conf:
            continue
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        area = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, iw * ih)
        if area < 0.06:
            continue
        boxes.append((x1, y1, x2, y2, score))

    if not boxes:
        return None
    boxes.sort(key=lambda t: (t[2] - t[0]) * (t[3] - t[1]), reverse=True)
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return _expand_xyxy(x1, y1, x2, y2, iw, ih, pad=0.04)


def rust_box_on_vehicle(
    xyxy,
    roi: Optional[tuple[int, int, int, int]],
    *,
    img_h: int,
    img_w: int,
) -> bool:
    """Центр бокса ржавчины должен быть на кузове, не на снегу/фоне."""
    if roi is None:
        return True
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    rx1, ry1, rx2, ry2 = roi
    rh = max(1.0, ry2 - ry1)
    # отрезаем полосу у земли (снег, трава)
    ry2_body = ry2 - rh * 0.10
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    if cx < rx1 or cx > rx2 or cy < ry1 or cy > ry2_body:
        return False
    box_area = max(1.0, (x2 - x1) * (y2 - y1))
    iw = max(1.0, min(x2, rx2) - max(x1, rx1))
    ih = max(1.0, min(y2, ry2_body) - max(y1, ry1))
    overlap = max(0.0, iw) * max(0.0, ih) / box_area
    return overlap >= 0.35


def crop_for_analysis(
    rgb: np.ndarray,
) -> tuple[np.ndarray, int, int, Optional[tuple[int, int, int, int]]]:
    """Кроп под ТС + смещение для глобальных координат боксов."""
    roi = detect_vehicle_roi(rgb)
    if roi is None:
        return rgb, 0, 0, None
    x1, y1, x2, y2 = roi
    return rgb[y1:y2, x1:x2].copy(), x1, y1, roi