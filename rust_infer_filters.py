# -*- coding: utf-8 -*-
"""Постобработка инференса body_rust: отсечение FP, NMS, пропуск не-кузова."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

# Пороги по умолчанию (бот / HITL / 4K)
DEFAULT_INFER_CONF = 0.08
DEFAULT_MIN_SCORE = 0.12
DEFAULT_IOU = 0.58
DEFAULT_MAX_DET = 28
DEFAULT_IMGSZ = 960

DAMAGE_CLASS_NAMES = frozenset(
    {
        "rust",
        "Rust",
        "iron rust",
        "corrosion",
        "mild-corrosion",
        "moderate-corrosion",
        "severe-corrosion",
        "copper corrosion",
        "corroded-part",
        "heuristic_rust",
        "llm_rust",
        "body_rust",
    }
)


_INTERIOR_CLF = None
_INTERIOR_CLF_TRIED = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTERIOR_CLF_PATH = os.path.join(BASE_DIR, "models", "interior_clf.joblib")


def _get_interior_clf():
    global _INTERIOR_CLF, _INTERIOR_CLF_TRIED
    if _INTERIOR_CLF_TRIED:
        return _INTERIOR_CLF
    _INTERIOR_CLF_TRIED = True
    if not os.path.isfile(INTERIOR_CLF_PATH):
        return None
    try:
        import joblib

        _INTERIOR_CLF = joblib.load(INTERIOR_CLF_PATH)
    except Exception:
        _INTERIOR_CLF = None
    return _INTERIOR_CLF


def frame_feature_vector(rgb: np.ndarray) -> list[float]:
    """Признаки для interior_clf (совпадают с scripts/train_interior_classifier.py)."""
    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    top = gray[: int(h * 0.35)]
    mid = gray[int(h * 0.3) : int(h * 0.7), int(w * 0.2) : int(w * 0.8)]
    bot = gray[int(h * 0.55) :]
    mid_rgb = rgb[int(h * 0.3) : int(h * 0.7), int(w * 0.2) : int(w * 0.8)]
    asp = h / max(w, 1)
    top_bright = float((top > 180).mean())
    mid_dark = float((mid < 80).mean()) if mid.size else 0.0
    mid_sat = float(mid_rgb.std(axis=2).mean()) if mid_rgb.size else 0.0
    bot_mid = float((bot > 55).mean()) if bot.size else 0.0
    cen_std = float(gray[int(h * 0.25) : int(h * 0.75), int(w * 0.15) : int(w * 0.85)].std())
    edge_lo = 0.0
    try:
        import cv2

        lo = gray[int(h * 0.45) :]
        if lo.size:
            edge_lo = float(cv2.Canny(lo.astype(np.uint8), 40, 120).mean()) / 255.0
    except Exception:
        pass
    return [asp, top_bright, mid_dark, mid_sat, bot_mid, cen_std, edge_lo]


def is_likely_exterior(rgb: np.ndarray) -> bool:
    """Явные признаки кузова снаружи — не режем такие кадры."""
    if rgb is None or rgb.size == 0:
        return False
    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    upper = gray[: int(h * 0.38)]
    lower = gray[int(h * 0.42) :]
    top_bright = (upper > 135).mean()
    sky_band = (upper > 160).mean()
    if lower.size == 0:
        return False
    lower_std = float(lower.std())
    lower_mean = float(lower.mean())
    # небо + авто / асфальт внизу
    if sky_band > 0.12 and lower_std > 22 and 35 < lower_mean < 175:
        return True
    if top_bright > 0.18 and lower_std > 28:
        return True
    try:
        import cv2

        lo_u8 = lower.astype(np.uint8)
        edges = cv2.Canny(lo_u8, 45, 130)
        if edges.mean() > 7.0 and sky_band > 0.06:
            return True
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if sky_band > 0.08 and float(hsv[int(h * 0.5) :, :, 1].mean()) > 22:
            return True
    except Exception:
        pass
    return False


def is_likely_interior(rgb: np.ndarray) -> bool:
    """
    Строгий салон: только уверенные кадры (педали, панель крупным планом).
    Сомнительные и все exterior-veto — False (YOLO всё равно запустится).
    """
    if rgb is None or rgb.size == 0:
        return False
    if is_likely_exterior(rgb):
        return False

    clf = _get_interior_clf()
    if clf is not None:
        try:
            import numpy as np

            vec = np.array([frame_feature_vector(rgb)], dtype=np.float64)
            prob = float(clf.predict_proba(vec)[0][1])
            if prob >= 0.76:
                return True
            if prob <= 0.30:
                return False
        except Exception:
            pass

    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    top_bright = (gray[: int(h * 0.32)] > 180).mean()
    mid_rgb = rgb[int(h * 0.3) : int(h * 0.7), int(w * 0.2) : int(w * 0.8)]
    mid_gray = mid_rgb.mean(axis=2)
    mid_sat = float(mid_rgb.std(axis=2).mean())
    mid_dark = (mid_gray < 75).mean()

    # вертикальный кадр педалей / подушек, почти без неба
    if h > w * 1.15 and mid_dark > 0.72 and top_bright < 0.04 and mid_sat < 28:
        return True

    # крупная торпеда: тёмный низ + светлое стекло сверху, низкая насыщенность пластика
    if (
        top_bright > 0.14
        and mid_dark > 0.62
        and mid_sat < 28
        and (gray[int(h * 0.55) :] < 70).mean() > 0.55
    ):
        return True
    return False


def is_likely_tire_closeup(rgb: np.ndarray) -> bool:
    h, w = rgb.shape[:2]
    if h <= w * 1.2:
        return False
    band = rgb[int(h * 0.25) : int(h * 0.9), int(w * 0.15) : int(w * 0.85)]
    gray = band.mean(axis=2)
    return float(gray.std()) < 28 and float(gray.mean()) < 95


def is_likely_cabin(rgb: np.ndarray) -> bool:
    """Салон: руль, торпеда, магнитола (часто даёт ложную «ржавчину» на пластике)."""
    if rgb is None or rgb.size == 0:
        return False
    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    cen = gray[int(h * 0.18) : int(h * 0.88), int(w * 0.08) : int(w * 0.92)]
    if cen.size == 0:
        return False
    dark = float((cen < 58).mean())
    std = float(cen.std())
    if dark > 0.38 and std > 30:
        return True
    wheel = gray[int(h * 0.32) : int(h * 0.78), int(w * 0.04) : int(w * 0.52)]
    if wheel.size and float((wheel < 52).mean()) > 0.36 and std > 26:
        if float((gray[int(h * 0.62) :] < 85).mean()) > 0.40:
            return True
    return False


def should_skip_rust_frame(rgb: np.ndarray) -> bool:
    """Не гонять детектор / не учитывать кадр."""
    if rgb is None or rgb.size == 0:
        return False
    if is_likely_cabin(rgb):
        return True
    if is_likely_interior(rgb):
        return True
    if is_likely_tire_closeup(rgb):
        return True
    return False


def hitl_confidence_floor(conf: float, min_conf: float) -> float:
    return max(float(min_conf), DEFAULT_MIN_SCORE, min(float(conf), 0.30))


def _clamp_xyxy(xyxy, iw: int, ih: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    x1 = max(0.0, min(x1, iw - 1))
    y1 = max(0.0, min(y1, ih - 1))
    x2 = max(x1 + 1, min(x2, iw))
    y2 = max(y1 + 1, min(y2, ih))
    return x1, y1, x2, y2


def rust_hue_ratio_rgb(rgb: np.ndarray, xyxy, *, exclude_blinker: bool = True) -> float:
    try:
        import cv2
    except ImportError:
        return 1.0
    ih, iw = rgb.shape[:2]
    x1, y1, x2, y2 = _clamp_xyxy(xyxy, iw, ih)
    crop = rgb[int(y1) : int(y2), int(x1) : int(x2)]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array((3, 38, 35)), np.array((22, 210, 235)))
    if exclude_blinker:
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        blink = (hue <= 18) & (sat >= 175) & (val >= 170)
        mask[blink] = 0
    return float((mask > 0).mean())


def filter_detection_box(
    xyxy,
    score: float,
    img_h: int,
    img_w: int,
    *,
    rgb: Optional[np.ndarray] = None,
    cls_name: str = "body_rust",
) -> bool:
    if cls_name == "car":
        return False
    if cls_name not in DAMAGE_CLASS_NAMES:
        return False
    if cls_name == "severe-corrosion" and score < 0.45:
        return False

    x1, y1, x2, y2 = _clamp_xyxy(xyxy, img_w, img_h)
    cy = (y1 + y2) / 2.0
    cx = (x1 + x2) / 2.0
    area = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, img_w * img_h)
    cy_n = cy / max(1.0, img_h)
    cx_n = cx / max(1.0, img_w)
    bw = (x2 - x1) / max(1.0, img_w)
    bh = (y2 - y1) / max(1.0, img_h)

    if score < 0.30 and area < 0.0010:
        return False
    if score < 0.40 and area < 0.00055:
        return False
    if cy_n < 0.12 and score < 0.52:
        return False
    if cy_n < 0.09 and score < 0.72:
        return False
    if cy_n > 0.93 and area < 0.025 and score < 0.42:
        return False
    if cy < img_h * 0.22 and area < 0.10 and score < 0.55:
        return False

    touch_edge = x1 <= img_w * 0.015 or x2 >= img_w * 0.985
    tall = bh > 0.22
    if touch_edge and tall and score < 0.48:
        return False
    if touch_edge and bh > 0.35 and score < 0.62:
        return False

    if 0.52 < cy_n < 0.90 and bw > 0.12 and bh > 0.12 and score < 0.50:
        if rgb is not None and rust_hue_ratio_rgb(rgb, (x1, y1, x2, y2)) < 0.045:
            return False

    if rgb is not None and score < 0.58:
        ratio = rust_hue_ratio_rgb(rgb, (x1, y1, x2, y2))
        need = 0.065 if score < 0.32 else 0.042 if score < 0.45 else 0.030
        if ratio < need:
            return False

    if cx_n > 0.18 and cx_n < 0.82 and cy_n > 0.70 and score < 0.38 and area < 0.004:
        return False

    in_headlight_zone = cy_n > 0.40 and (cx_n < 0.38 or cx_n > 0.62)
    if in_headlight_zone and rgb is not None:
        ratio = rust_hue_ratio_rgb(rgb, (x1, y1, x2, y2))
        if score < 0.84 and ratio < 0.06:
            return False
        try:
            import cv2

            crop = rgb[int(y1) : int(y2), int(x1) : int(x2)]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
                sat, val = hsv[:, :, 1], hsv[:, :, 2]
                lens_like = float(((val > 185) & (sat < 65)).mean())
                if lens_like > 0.20 and score < 0.88:
                    return False
        except Exception:
            pass

    return True


def _iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1e-9)


def nms_xyxy_scored(
    items: list[tuple[tuple[float, float, float, float], float, Any]],
    iou_thr: float = DEFAULT_IOU,
    max_det: int = DEFAULT_MAX_DET,
) -> list[tuple[tuple[float, float, float, float], float, Any]]:
    items = sorted(items, key=lambda t: t[1], reverse=True)
    kept: list[tuple[tuple[float, float, float, float], float, Any]] = []
    for box, score, extra in items:
        if len(kept) >= max_det:
            break
        if any(_iou_xyxy(box, k[0]) >= iou_thr for k in kept):
            continue
        kept.append((box, score, extra))
    return kept


def class_name_from_model(names: dict, cls_id: int) -> str:
    raw = names.get(cls_id, names.get(str(cls_id), str(cls_id)))
    s = str(raw)
    if s in DAMAGE_CLASS_NAMES:
        return s
    if len(names) == 1:
        only = str(next(iter(names.values())))
        return only if only in DAMAGE_CLASS_NAMES else "body_rust"
    if s.isdigit() or s in {"object", "item", "class0"}:
        return "body_rust"
    return s


def extract_filtered_detections(
    result,
    rgb: np.ndarray,
    *,
    min_score: float,
    iou: float = DEFAULT_IOU,
    max_det: int = DEFAULT_MAX_DET,
) -> list[dict]:
    ih, iw = rgb.shape[:2]
    names = {}
    model = getattr(result, "model", None)
    if model is not None:
        names = getattr(model, "names", {}) or {}
    if not names:
        names = getattr(result, "names", {}) or {}

    det = getattr(result, "boxes", None)
    if det is None or len(det) == 0:
        return []

    scored: list[tuple[tuple[float, float, float, float], float, str]] = []
    for box in det:
        score = float(box.conf.item()) if hasattr(box.conf, "item") else float(box.conf)
        if score < min_score:
            continue
        cls_id = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
        cls_name = class_name_from_model(names, cls_id)
        xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy, "tolist") else box.xyxy.cpu().numpy()[0]
        if not filter_detection_box(xyxy, score, ih, iw, rgb=rgb, cls_name=cls_name):
            continue
        x1, y1, x2, y2 = _clamp_xyxy(xyxy, iw, ih)
        scored.append(((x1, y1, x2, y2), score, cls_name))

    kept = nms_xyxy_scored(scored, iou_thr=iou, max_det=max_det)
    return [
        {
            "xyxy": [round(v, 1) for v in box],
            "score": round(score, 3),
            "class": cls_name,
        }
        for box, score, cls_name in kept
    ]


def detections_to_yolo_lines(dets: list[dict], img_w: int, img_h: int, class_id: int = 0) -> list[str]:
    lines = []
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        nw = (x2 - x1) / img_w
        nh = (y2 - y1) / img_h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def draw_detections_bgr(image_bgr, dets: list[dict], *, label_prefix: str = "body_rust"):
    try:
        import cv2
    except ImportError:
        return image_bgr
    out = image_bgr.copy()
    color = (255, 140, 0)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["xyxy"])
        sc = d["score"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = f"{label_prefix} {sc:.2f}"
        cv2.putText(out, txt, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out


def infer_kw_defaults(device: Any = 0, imgsz: int = DEFAULT_IMGSZ) -> dict:
    return dict(
        device=device,
        imgsz=imgsz,
        conf=DEFAULT_INFER_CONF,
        iou=DEFAULT_IOU,
        max_det=60,
        agnostic_nms=True,
        verbose=False,
    )


HITL_NEGATIVES_INBOX = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "datasets",
    "car_rust_hitl",
    "negatives_inbox",
)