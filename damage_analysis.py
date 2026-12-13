# -*- coding: utf-8 -*-
"""Коррозия по фото: в боте GLM-боксы; YOLO остаётся для обучения и ручных прогонов."""

from __future__ import annotations

import os
import re
import threading
from collections import Counter
from typing import Optional

import numpy as np

from car_roi import crop_for_analysis, rust_box_on_vehicle
from rust_infer_filters import (
    DEFAULT_IOU,
    DEFAULT_MAX_DET,
    class_name_from_model,
    extract_filtered_detections,
    filter_detection_box,
    hitl_confidence_floor,
    is_likely_interior,
    nms_xyxy_scored,
    should_skip_rust_frame,
)

_model = None
_model_path_loaded: Optional[str] = None
_model_lock = threading.Lock()
_model_error: Optional[str] = None


def _snap_imgsz(imgsz: int) -> int:
    n = max(32, int(imgsz))
    return ((n + 31) // 32) * 32

LABEL_RU = {
    "rust": "ржавчина",
    "Rust": "ржавчина",
    "iron rust": "ржавчина",
    "corrosion": "коррозия",
    "mild-corrosion": "лёгкая коррозия",
    "moderate-corrosion": "умеренная коррозия",
    "severe-corrosion": "сильная коррозия",
    "copper corrosion": "медная коррозия",
    "corroded-part": "корродированная деталь",
    "heuristic_rust": "вероятная коррозия (цвет)",
    "llm_rust": "ржавчина (LLM)",
    "body_rust": "ржавчина (YOLO)",
}

DAMAGE_CLASSES = {
    "rust", "Rust", "iron rust", "corrosion", "mild-corrosion",
    "moderate-corrosion", "severe-corrosion", "copper corrosion", "corroded-part",
    "heuristic_rust", "llm_rust", "body_rust",
}

IGNORE_YOLO_CLASSES = {"car"}


def _class_name_from_model(names: dict, cls_id: int) -> str:
    return class_name_from_model(names, cls_id)


def _confidence_floor(conf: float, min_conf: float, names: dict) -> float:
    labels = {_class_name_from_model(names, i) for i in names}
    if labels <= {"body_rust"} or len(names) == 1:
        return hitl_confidence_floor(conf, min_conf)
    return max(conf, min_conf)

DESC_RUST = re.compile(r"ржав|корроз|прожог|прогар|сквозн|гни[ёе]", re.I)
DESC_DENT = re.compile(r"вмят|поврежден|удар|краш|царап|скол|бит", re.I)


def _label_ru(name: str) -> str:
    return LABEL_RU.get(name, name)


def model_path(base_dir: str, env_path: str) -> str:
    raw = (env_path or "").strip()
    if raw:
        return raw if os.path.isabs(raw) else os.path.join(base_dir, raw)
    return os.path.join(base_dir, "rust_model.pt")


def _load_model(path: str):
    global _model, _model_error, _model_path_loaded
    path = os.path.abspath(path)
    with _model_lock:
        if _model is not None and _model_path_loaded == path:
            return _model
        if _model_path_loaded != path:
            _model = None
            _model_error = None
        if _model_error and _model_path_loaded == path:
            raise RuntimeError(_model_error)
        if not os.path.isfile(path):
            _model_error = f"модель не найдена: {path}"
            _model_path_loaded = path
            raise RuntimeError(_model_error)
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            _model_error = "не установлен пакет ultralytics"
            raise RuntimeError(_model_error) from exc
        try:
            _model = YOLO(path)
            _model_path_loaded = path
            _model_error = None
        except Exception as exc:
            _model_error = str(exc)
            raise RuntimeError(_model_error) from exc
        return _model


def description_hints(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    hints = []
    if DESC_RUST.search(text):
        hints.append("в описании указана ржавчина/коррозия")
    if DESC_DENT.search(text):
        hints.append("в описании указаны вмятины/повреждения кузова")
    return hints


def _variant_tiles_rgb(
    rgb: np.ndarray,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    full_frame_only: bool = False,
) -> list[tuple[np.ndarray, int, int]]:
    h, w = rgb.shape[:2]
    if full_frame_only or h < 32 or w < 32:
        return [(rgb, offset_x, offset_y)]
    y0 = int(h * 0.28)
    y1 = int(h * 0.55)
    mid = w // 2
    regions = [
        (0, 0, w, h),
        (0, y0, w, h),
        (0, y0, mid, h),
        (mid, y0, w, h),
        (0, y1, mid, h),
        (mid, y1, w, h),
    ]
    out: list[tuple[np.ndarray, int, int]] = []
    for x1, y1, x2, y2 in regions:
        if x2 <= x1 or y2 <= y1:
            continue
        out.append((rgb[y1:y2, x1:x2].copy(), offset_x + x1, offset_y + y1))
    return out or [(rgb, offset_x, offset_y)]


def _frame_tiles(path: str, *, full_frame_only: bool = False):
    """Тайлы в координатах полного кадра + ROI автомобиля."""
    from PIL import Image

    full_rgb = np.array(Image.open(path).convert("RGB"))
    ih, iw = full_rgb.shape[:2]
    if should_skip_rust_frame(full_rgb) and not full_frame_only:
        return full_rgb, [(full_rgb, 0, 0)], None

    work, ox, oy, car_roi = crop_for_analysis(full_rgb)
    if full_frame_only:
        tiles = [(work, ox, oy)]
    else:
        tiles = _variant_tiles_rgb(work, offset_x=ox, offset_y=oy)
    return full_rgb, tiles, car_roi


def _variant_tiles(path: str, *, full_frame_only: bool = False) -> list[tuple[np.ndarray, int, int]]:
    _full, tiles, _roi = _frame_tiles(path, full_frame_only=full_frame_only)
    return tiles


def _image_variants(path: str, *, full_frame_only: bool = False) -> list[tuple[str, np.ndarray]]:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    w, h = img.size
    full = np.array(img)
    if full_frame_only or should_skip_rust_frame(full):
        return [("full", full)]

    y0 = int(h * 0.28)
    y1 = int(h * 0.55)
    mid = w // 2
    tagged = [
        ("full", (0, 0, w, h)),
        ("lower", (0, y0, w, h)),
        ("rocker_left", (0, y0, mid, h)),
        ("rocker_right", (mid, y0, w, h)),
        ("wheel_left", (0, y1, mid, h)),
        ("wheel_right", (mid, y1, w, h)),
    ]
    return [(name, np.array(img.crop(box))) for name, box in tagged]


def _rust_color_score_rgb(image: np.ndarray) -> float:
    try:
        import cv2
    except ImportError:
        return 0.0
    if image is None or image.size == 0:
        return 0.0
    if is_likely_interior(image):
        return 0.0
    h = image.shape[0]
    roi = image[int(h * 0.12) : int(h * 0.78), :, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array((0, 45, 35)), np.array((22, 255, 230)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return float((mask > 0).mean())


def _box_ok_for_exterior(
    box_xyxy,
    cls_name: str,
    score: float,
    img_h: int,
    img_w: int,
    rgb: Optional[np.ndarray] = None,
) -> bool:
    if cls_name in IGNORE_YOLO_CLASSES:
        return False
    if cls_name not in DAMAGE_CLASSES:
        return False
    return filter_detection_box(
        box_xyxy, score, img_h, img_w, rgb=rgb, cls_name=cls_name,
    )


def _collect_yolo_hits(model, names, image, conf: float, imgsz: int, min_conf: float) -> list[dict]:
    hits = []
    if image is None or image.size == 0:
        return hits
    model_names = getattr(model, "names", None) or names or {}
    floor = _confidence_floor(conf, min_conf, model_names)
    try:
        results = model.predict(
            image,
            conf=min(conf, floor),
            iou=DEFAULT_IOU,
            max_det=50,
            agnostic_nms=True,
            imgsz=_snap_imgsz(imgsz),
            verbose=False,
        )
    except Exception:
        return hits
    if not results:
        return hits
    for d in extract_filtered_detections(
        results[0], image, min_score=floor, iou=DEFAULT_IOU, max_det=DEFAULT_MAX_DET,
    ):
        cls_name = d["class"]
        hits.append({
            "class": cls_name,
            "label": _label_ru(cls_name),
            "confidence": round(d["score"], 2),
            "xyxy": d["xyxy"],
        })
    return hits


def _box_iou_xyxy(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _hits_from_glm_boxes(boxes: list[dict]) -> list[dict]:
    hits: list[dict] = []
    for box in boxes:
        try:
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        hits.append({
            "class": "llm_rust",
            "label": "ржавчина (GLM)",
            "confidence": round(float(box.get("confidence", 0.6)), 2),
            "xyxy": (x1, y1, x2, y2),
            "glm_note": str(box.get("note") or "")[:160],
        })
    return hits


def _merge_photo_hits(yolo_hits: list[dict], glm_hits: list[dict], *, mode: str) -> list[dict]:
    """
    Совмещение зон на одном кадре. При расхождении YOLO vs GLM — остаётся GLM.
    """
    mode = (mode or "merge").strip().lower()
    yolo_hits = [h for h in yolo_hits if h.get("class") != "heuristic_rust"]
    if mode == "replace" and glm_hits:
        return [dict(h) for h in glm_hits]
    if not glm_hits:
        return yolo_hits
    if not yolo_hits:
        return [dict(h) for h in glm_hits]

    glm_out = [dict(h) for h in glm_hits]
    iou_confirm = 0.28
    for yh in yolo_hits:
        ybox = yh.get("xyxy")
        if not ybox:
            continue
        for gh in glm_out:
            gbox = gh.get("xyxy")
            if gbox and _box_iou_xyxy(ybox, gbox) >= iou_confirm:
                gh["confidence"] = round(
                    max(float(gh.get("confidence", 0)), float(yh.get("confidence", 0))),
                    2,
                )
                gh["yolo_confirmed"] = True
                break
    return glm_out


def _llm_boxes_mode(backend: str, explicit: Optional[str]) -> str:
    raw = (explicit or os.environ.get("DAMAGE_LLM_BOXES") or "").strip().lower()
    if raw in ("off", "0", "false", "no"):
        return "off"
    if raw in ("merge", "replace"):
        return raw
    if backend == "hybrid":
        return "merge"
    if backend == "llm":
        return "replace"
    return "off"


def _paths_for_glm_prioritized(
    paths: list,
    by_file: dict,
    *,
    max_photos: int,
) -> list[str]:
    """Сначала кадры, где YOLO что-то нашёл — их GLM должен пересмотреть."""
    with_det: list[str] = []
    rest: list[str] = []
    for path in paths:
        name = os.path.basename(path)
        row = by_file.get(name)
        if not row or row.get("skipped") == "interior":
            continue
        has_box = any(
            h.get("xyxy") and h.get("class") not in ("heuristic_rust",)
            for h in (row.get("hits") or [])
        )
        (with_det if has_box else rest).append(path)
    cap = max(1, max_photos)
    return (with_det + rest)[:cap]


def _apply_glm_to_photo_row(row: dict, glm: dict, *, mode: str) -> dict:
    out = dict(row)
    out["glm_checked"] = True
    glm_hits = _hits_from_glm_boxes(glm.get("boxes") or [])
    glm_rust = bool(glm.get("rust_on_body"))
    summary = (glm.get("summary_ru") or "").strip()
    if summary:
        out["glm_summary"] = summary[:300]
    if glm_hits:
        out["hits"] = _merge_photo_hits(out.get("hits") or [], glm_hits, mode=mode)
    else:
        out["hits"] = []
    out["glm_rust"] = glm_rust
    out["glm_boxes"] = len(glm_hits)
    return out


def _enrich_report_with_glm_boxes(
    report: dict,
    paths: list,
    *,
    mode: str = "merge",
    max_photos: int = 12,
    timeout: int = 120,
) -> dict:
    if not report.get("ok"):
        return report
    try:
        from damage_llm import detect_rust_boxes_glm, llm_available
    except ImportError:
        return report
    if not llm_available():
        return report

    per_photo = report.get("per_photo") or []
    by_file = {row.get("file"): row for row in per_photo}
    glm_checked = 0
    glm_with_boxes = 0
    glm_paths = _paths_for_glm_prioritized(paths, by_file, max_photos=max_photos)
    for path in glm_paths:
        name = os.path.basename(path)
        row = by_file.get(name)
        if not row:
            continue
        try:
            glm = detect_rust_boxes_glm(path, timeout=timeout)
        except Exception:
            continue
        if not glm.get("ok"):
            continue
        updated = _apply_glm_to_photo_row(row, glm, mode=mode)
        by_file[name] = updated
        glm_checked += 1
        if updated.get("glm_boxes", 0):
            glm_with_boxes += 1

    if not glm_checked:
        return report

    per_photo = list(report.get("per_photo") or [])
    for i, row in enumerate(per_photo):
        fn = row.get("file")
        if fn in by_file:
            per_photo[i] = by_file[fn]

    total = Counter()
    photos_with_hits = 0
    for row in per_photo:
        hits = row.get("hits") or []
        if hits and row.get("skipped") != "interior":
            photos_with_hits += 1
        for h in hits:
            total[h.get("class") or "llm_rust"] += 1

    report = dict(report)
    report["per_photo"] = per_photo
    report["photos_with_hits"] = photos_with_hits
    report["detection_count"] = sum(total.values())
    report["by_class"] = [
        {
            "class": cls,
            "label": _label_ru(cls) if cls != "heuristic_rust" else "вероятная коррозия (цвет)",
            "count": count,
        }
        for cls, count in total.most_common()
    ]
    engine = report.get("engine") or "yolo"
    if "glm" not in engine:
        report["engine"] = f"{engine}+glm_boxes"
    lines = [report.get("summary_html") or ""]
    lines.append(
        f"<i>Разметка GLM</i> ({mode}): проверено <b>{glm_checked}</b> фото, "
        f"с боксами <b>{glm_with_boxes}</b> (приоритет над YOLO)"
    )
    report["summary_html"] = "\n".join(line for line in lines if line)
    report["glm_box_photos"] = glm_with_boxes
    report["glm_checked_photos"] = glm_checked
    return report


def _analyze_glm_boxes(
    paths: list,
    *,
    description: str,
    hints: list,
    max_photos: int,
    timeout: int,
    skip_interior: bool,
) -> dict:
    try:
        from damage_llm import detect_rust_boxes_glm, llm_available
    except ImportError:
        return {"ok": False, "error": "damage_llm недоступен"}
    if not llm_available():
        return {"ok": False, "error": "не задан llm_api / DAMAGE_LLM_API_KEY"}

    per_photo = []
    total = Counter()
    photos_with_hits = 0
    skipped_interior = 0
    rust_summaries: list[str] = []

    for path in paths[: max(1, max_photos)]:
        from PIL import Image

        try:
            full_rgb = np.array(Image.open(path).convert("RGB"))
        except OSError:
            continue
        name = os.path.basename(path)
        if skip_interior and should_skip_rust_frame(full_rgb):
            skipped_interior += 1
            per_photo.append({"file": name, "hits": [], "skipped": "interior"})
            continue
        glm = detect_rust_boxes_glm(path, timeout=timeout)
        hits = _hits_from_glm_boxes((glm.get("boxes") or []) if glm.get("ok") else [])
        if hits:
            photos_with_hits += 1
            for h in hits:
                total[h["class"]] += 1
        if glm.get("summary_ru"):
            rust_summaries.append(glm["summary_ru"].strip())
        per_photo.append({
            "file": name,
            "hits": hits,
            "heuristic_score": None,
            "glm_rust": bool(glm.get("rust_on_body")),
            "glm_checked": True,
        })

    body_analyzed = max(0, len(paths) - skipped_interior)
    summary_lines = [
        "<b>Анализ GLM (боксы)</b>",
    ]
    if rust_summaries:
        summary_lines.append(rust_summaries[0][:500])
    if photos_with_hits:
        summary_lines.append(
            f"Ржавчина по боксам GLM: <b>{photos_with_hits}</b> из <b>{body_analyzed}</b> фото кузова"
        )
    elif body_analyzed:
        summary_lines.append("Явных боксов ржавчины GLM не выделил.")
    if hints:
        summary_lines.append("<i>Текст объявления</i>: " + "; ".join(hints))

    return {
        "ok": True,
        "engine": "glm_boxes",
        "photos_analyzed": len(paths),
        "photos_skipped_interior": skipped_interior,
        "photos_body_analyzed": body_analyzed,
        "photos_with_hits": photos_with_hits,
        "detection_count": sum(total.values()),
        "by_class": [
            {"class": "llm_rust", "label": "ржавчина (GLM)", "count": total.get("llm_rust", 0)}
        ],
        "per_photo": per_photo,
        "description_hints": hints,
        "summary_html": "\n".join(summary_lines),
    }


def _merge_reports(yolo: dict, llm: dict) -> dict:
    if not llm.get("ok"):
        return yolo
    if not yolo.get("ok"):
        return llm
    yolo_hits = yolo.get("photos_with_hits") or 0
    llm_hits = llm.get("photos_with_hits") or 0
    if yolo_hits >= llm_hits:
        primary, secondary = yolo, llm
    else:
        primary, secondary = llm, yolo
    lines = [primary.get("summary_html") or ""]
    if secondary.get("photos_with_hits"):
        lines.append("")
        lines.append("<i>Дополнительно (второй движок)</i>: " + (secondary.get("summary_html") or ""))
    merged = dict(primary)
    merged["engine"] = f"{yolo.get('engine', 'yolo')}+{llm.get('engine', 'llm')}"
    merged["summary_html"] = "\n".join(line for line in lines if line)
    merged["llm_raw"] = llm.get("llm_raw")
    return merged


def analyze_car_photos(
    photo_paths: list,
    *,
    model_file: str = "",
    description: str = "",
    conf: float = 0.25,
    min_conf: float = 0.38,
    imgsz: int = 1280,
    max_photos: int = 12,
    hsv_threshold: float = 0.012,
    use_heuristic: bool = True,
    skip_interior: bool = True,
    backend: str = "glm",
    llm_box_timeout: int = 120,
) -> dict:
    paths = [p for p in photo_paths if p and os.path.isfile(p)][: max(1, max_photos)]
    if not paths:
        return {"ok": False, "error": "нет фото для анализа"}

    hints = description_hints(description)
    backend = (backend or "glm").strip().lower()
    if backend == "yolo":
        if not model_file:
            return {"ok": False, "error": "не задан model_file для YOLO"}
        return _analyze_yolo(
            paths,
            model_file=model_file,
            description=description,
            conf=conf,
            min_conf=min_conf,
            imgsz=imgsz,
            hsv_threshold=hsv_threshold,
            use_heuristic=use_heuristic,
            skip_interior=skip_interior,
            hints=hints,
        )

    return _analyze_glm_boxes(
        paths,
        description=description,
        hints=hints,
        max_photos=max_photos,
        timeout=llm_box_timeout,
        skip_interior=skip_interior,
    )


def _analyze_yolo(
    paths: list,
    *,
    model_file: str,
    description: str,
    conf: float,
    min_conf: float,
    imgsz: int,
    hsv_threshold: float,
    use_heuristic: bool,
    skip_interior: bool,
    hints: list,
) -> dict:
    report = _analyze_yolo_pass(
        paths,
        model_file=model_file,
        description=description,
        conf=conf,
        min_conf=min_conf,
        imgsz=imgsz,
        hsv_threshold=hsv_threshold,
        use_heuristic=use_heuristic,
        skip_interior=skip_interior,
        hints=hints,
    )
    if skip_interior and report.get("inconclusive"):
        fallback = _analyze_yolo_pass(
            paths,
            model_file=model_file,
            description=description,
            conf=conf,
            min_conf=min_conf,
            imgsz=imgsz,
            hsv_threshold=hsv_threshold,
            use_heuristic=use_heuristic,
            skip_interior=False,
            hints=hints,
        )
        note = (
            "⚠️ <i>Фильтр салона отсёк все кадры — повторный анализ без пропуска "
            "(чтобы не терять кузов снаружи).</i>"
        )
        fallback["summary_html"] = note + "\n" + (fallback.get("summary_html") or "")
        fallback["interior_filter_fallback"] = True
        fallback["photos_skipped_interior_first_pass"] = report.get("photos_skipped_interior", 0)
        return fallback
    return report


def _analyze_yolo_pass(
    paths: list,
    *,
    model_file: str,
    description: str,
    conf: float,
    min_conf: float,
    imgsz: int,
    hsv_threshold: float,
    use_heuristic: bool,
    skip_interior: bool,
    hints: list,
) -> dict:
    heuristic_scores: list[float] = []
    try:
        model = _load_model(model_file)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}

    names = getattr(model, "names", {}) or {}
    total = Counter()
    per_photo = []
    photos_with_hits = 0
    photos_heuristic = 0
    skipped_interior = 0
    car_roi_frames = 0

    for path in paths:
        full_rgb, tiles, car_roi = _frame_tiles(path, full_frame_only=False)
        ih, iw = full_rgb.shape[:2]
        if car_roi is not None:
            car_roi_frames += 1
        interior = skip_interior and should_skip_rust_frame(full_rgb)
        if interior:
            skipped_interior += 1
            per_photo.append({
                "file": os.path.basename(path),
                "hits": [],
                "heuristic_score": None,
                "skipped": "interior",
            })
            continue

        file_hits = []
        pooled: list[tuple[tuple[float, float, float, float], float, dict]] = []
        file_heur = 0.0
        for tile_rgb, ox, oy in tiles:
            if use_heuristic:
                score = _rust_color_score_rgb(tile_rgb)
                file_heur = max(file_heur, score)
                heuristic_scores.append(score)
            for hit in _collect_yolo_hits(model, names, tile_rgb, conf, imgsz, min_conf):
                x1, y1, x2, y2 = hit["xyxy"]
                gbox = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
                if not rust_box_on_vehicle(gbox, car_roi, img_h=ih, img_w=iw):
                    continue
                if car_roi is not None and float(hit["confidence"]) < 0.34:
                    continue
                pooled.append((gbox, float(hit["confidence"]), hit))
        for box, _sc, hit in nms_xyxy_scored(
            pooled, iou_thr=DEFAULT_IOU, max_det=DEFAULT_MAX_DET,
        ):
            if not rust_box_on_vehicle(box, car_roi, img_h=ih, img_w=iw):
                continue
            entry = {k: v for k, v in hit.items() if k != "xyxy"}
            entry["xyxy"] = tuple(int(v) for v in box)
            file_hits.append(entry)

        heuristic_flag = use_heuristic and file_heur >= hsv_threshold

        if file_hits:
            photos_with_hits += 1
        elif heuristic_flag:
            photos_heuristic += 1
            file_hits.append({
                "class": "heuristic_rust",
                "label": "вероятная коррозия (цвет)",
                "confidence": round(min(0.92, 0.45 + file_heur * 35), 2),
            })
            total["heuristic_rust"] += 1

        for hit in file_hits:
            if hit["class"] != "heuristic_rust":
                total[hit["class"]] += 1

        per_photo.append({
            "file": os.path.basename(path),
            "hits": file_hits,
            "heuristic_score": round(file_heur, 4) if use_heuristic else None,
            "car_roi": car_roi is not None,
        })

    by_class = [
        {
            "class": cls,
            "label": _label_ru(cls) if cls != "heuristic_rust" else "вероятная коррозия (цвет)",
            "count": count,
        }
        for cls, count in total.most_common()
    ]

    max_heur = max(heuristic_scores) if heuristic_scores else 0.0
    body_analyzed = max(0, len(paths) - skipped_interior)
    summary_lines = []

    if car_roi_frames:
        summary_lines.append(
            f"<i>Зона анализа: кузов авто (YOLO), кадров с детекцией машины: "
            f"<b>{car_roi_frames}</b> из <b>{body_analyzed}</b></i>"
        )

    if skipped_interior:
        summary_lines.append(
            f"<i>Пропущено кадров салона/моторного отсека: <b>{skipped_interior}</b> "
            f"(кузовных в анализе: <b>{body_analyzed}</b>)</i>"
        )

    if body_analyzed == 0:
        summary_lines.append(
            "⚠️ <b>Кадров кузова для анализа не осталось</b> — все фото отсеклись как салон, "
            "вывод о коррозии по ним делать нельзя."
        )
    elif total:
        yolo_only = sum(c for k, c in total.items() if k != "heuristic_rust")
        if yolo_only:
            summary_lines.append(
                f"Нейросеть: дефекты на <b>{photos_with_hits}</b> из <b>{body_analyzed}</b> фото кузова"
            )
        if total.get("heuristic_rust"):
            summary_lines.append(
                f"Эвристика цвета: подозрение на ржавчину на <b>{photos_heuristic}</b> фото"
            )
        for row in by_class[:8]:
            summary_lines.append(f"• {row['label']}: <b>{row['count']}</b>")
    elif hints:
        summary_lines.append("⚠️ <b>На фото модель не уверена</b>, но:")
        for hint in hints:
            summary_lines.append(f"• {hint}")
        if use_heuristic and max_heur >= hsv_threshold * 0.5:
            summary_lines.append(
                f"• по оттенку на нижней части кузова возможна коррозия "
                f"(оценка {max_heur * 100:.1f}%)"
            )
    else:
        summary_lines.append(
            "Явных дефектов коррозии на фото кузова не найдено; смотрите описание и живой осмотр."
        )

    if hints and total:
        summary_lines.append("")
        summary_lines.append("<i>Текст объявления</i>: " + "; ".join(hints))

    try:
        from bot_logging import get_logger

        get_logger("damage").info(
            "yolo photos=%s skipped_interior=%s body=%s car_roi_frames=%s "
            "yolo_hits=%s heuristic=%s detections=%s",
            len(paths),
            skipped_interior,
            body_analyzed,
            car_roi_frames,
            photos_with_hits,
            photos_heuristic,
            sum(total.values()),
        )
    except Exception:
        pass

    return {
        "ok": True,
        "engine": "yolo",
        "photos_analyzed": len(paths),
        "photos_skipped_interior": skipped_interior,
        "photos_body_analyzed": body_analyzed,
        "inconclusive": body_analyzed == 0,
        "photos_with_hits": photos_with_hits + photos_heuristic,
        "detection_count": sum(total.values()),
        "by_class": by_class,
        "per_photo": per_photo,
        "description_hints": hints,
        "max_heuristic_score": round(max_heur, 4),
        "summary_html": "\n".join(summary_lines),
    }


def _heuristic_mask_bgr(
    image_bgr,
    threshold: float = 0.008,
    car_roi: Optional[tuple[int, int, int, int]] = None,
) -> Optional[np.ndarray]:
    try:
        import cv2
    except ImportError:
        return None
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if is_likely_interior(rgb):
        return None
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    band = hsv[int(h * 0.12) : int(h * 0.78), :, :]
    mask_band = cv2.inRange(band, np.array((0, 45, 35)), np.array((22, 255, 230)))
    mask_band = cv2.morphologyEx(mask_band, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * 0.12) : int(h * 0.78), :] = mask_band
    if car_roi is not None:
        rx1, ry1, rx2, ry2 = car_roi
        rh = max(1, ry2 - ry1)
        ry2b = ry2 - int(rh * 0.10)
        clipped = np.zeros_like(mask)
        clipped[ry1:ry2b, rx1:rx2] = mask[ry1:ry2b, rx1:rx2]
        mask = clipped
    if float((mask > 0).mean()) < threshold:
        return None
    return mask


def _imwrite_bgr(path: str, image_bgr) -> bool:
    """cv2.imwrite падает на путях с кириллицей на Windows."""
    try:
        import cv2
    except ImportError:
        return False
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except OSError:
        return False


def _draw_filtered_boxes(image_bgr, model, names, conf: float, imgsz: int, min_conf: float):
    import cv2

    from rust_infer_filters import draw_detections_bgr

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if should_skip_rust_frame(rgb):
        return image_bgr, False

    names = getattr(model, "names", {}) or {}
    floor = _confidence_floor(conf, min_conf, names)
    results = model.predict(
        rgb,
        conf=min(conf, floor),
        iou=DEFAULT_IOU,
        max_det=50,
        agnostic_nms=True,
        imgsz=imgsz,
        verbose=False,
    )
    if not results:
        return image_bgr, False
    dets = extract_filtered_detections(
        results[0], rgb, min_score=floor, iou=DEFAULT_IOU, max_det=DEFAULT_MAX_DET,
    )
    if not dets:
        return image_bgr, False
    out = draw_detections_bgr(image_bgr, dets, label_prefix="ржавчина")
    return out, True


def _hit_overlay_label(hit: dict) -> str:
    cls = hit.get("class") or ""
    conf = float(hit.get("confidence", 0))
    if cls == "llm_rust":
        return f"GLM {conf:.2f}"
    if cls in ("body_rust", "rust", "Rust"):
        return f"YOLO {conf:.2f}"
    return f"{hit.get('label', 'ржавчина')} {conf:.2f}"


def _box_hits_for_draw(hits: list[dict]) -> list[dict]:
    return [
        h
        for h in hits
        if h.get("xyxy") and h.get("class") != "heuristic_rust"
    ]


def _draw_hits_on_bgr(image_bgr, hits: list[dict]) -> bool:
    import cv2

    drew = False
    for hit in _box_hits_for_draw(hits):
        xyxy = hit.get("xyxy")
        if not xyxy or len(xyxy) < 4:
            continue
        X1, Y1, X2, Y2 = (int(v) for v in xyxy[:4])
        if X2 <= X1 or Y2 <= Y1:
            continue
        is_glm = hit.get("class") == "llm_rust"
        color = (0, 165, 255) if is_glm else (0, 140, 255)
        cv2.rectangle(image_bgr, (X1, Y1), (X2, Y2), color, 2)
        label = _hit_overlay_label(hit)
        cv2.putText(
            image_bgr,
            label,
            (X1, max(18, Y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
        drew = True
    return drew


def _per_photo_row(damage_report: dict, path: str) -> Optional[dict]:
    name = os.path.basename(path)
    for item in damage_report.get("per_photo") or []:
        if item.get("file") == name:
            return item
    return None


def _annotate_photo_from_report(path: str, damage_report: dict):
    import cv2
    from PIL import Image

    row = _per_photo_row(damage_report, path)
    if not row or row.get("skipped") == "interior":
        return None
    hits = _box_hits_for_draw(row.get("hits") or [])
    if row.get("glm_checked"):
        hits = [h for h in hits if h.get("class") == "llm_rust"]
    if not hits:
        return None
    try:
        full_rgb = np.array(Image.open(path).convert("RGB"))
    except OSError:
        return None
    out = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR)
    if not _draw_hits_on_bgr(out, hits):
        return None
    return out


def _annotate_photo_bgr(
    path: str,
    model,
    names: dict,
    conf: float,
    imgsz: int,
    min_conf: float,
    *,
    hsv_threshold: float,
    use_heuristic: bool,
    skip_interior: bool,
):
    """Рисует боксы на полном кадре (те же тайлы, что в analyze_car_photos)."""
    import cv2
    from PIL import Image

    try:
        full_rgb, tiles, car_roi = _frame_tiles(path)
    except OSError:
        return None
    if skip_interior and should_skip_rust_frame(full_rgb):
        return None
    full_bgr = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR)
    out = full_bgr.copy()
    ih, iw = out.shape[:2]
    drew = False
    drawn_boxes: set[tuple] = set()
    model_names = getattr(model, "names", None) or names or {}
    for tile_rgb, ox, oy in tiles:
        for hit in _collect_yolo_hits(model, model_names, tile_rgb, conf, imgsz, min_conf):
            x1, y1, x2, y2 = hit["xyxy"]
            gbox = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            if not rust_box_on_vehicle(gbox, car_roi, img_h=ih, img_w=iw):
                continue
            X1, Y1, X2, Y2 = int(gbox[0]), int(gbox[1]), int(gbox[2]), int(gbox[3])
            key = (hit["class"], hit["confidence"], X1, Y1, X2, Y2)
            if key in drawn_boxes:
                continue
            drawn_boxes.add(key)
            if not _box_ok_for_exterior(
                (X1, Y1, X2, Y2), hit["class"], hit["confidence"], ih, iw, rgb=full_rgb,
            ):
                continue
            color = (0, 140, 255)
            cv2.rectangle(out, (X1, Y1), (X2, Y2), color, 2)
            label = _hit_overlay_label(hit)
            cv2.putText(out, label, (X1, max(18, Y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            drew = True
    if use_heuristic:
        mask = _heuristic_mask_bgr(full_bgr, threshold=hsv_threshold, car_roi=car_roi)
        if mask is not None:
            drew = True
            overlay = out.copy()
            color_layer = np.zeros_like(overlay)
            color_layer[:, :] = (0, 140, 255)
            blended = cv2.bitwise_and(color_layer, color_layer, mask=mask)
            cv2.addWeighted(blended, 0.45, overlay, 0.55, 0, out)
    if not drew:
        return None
    return out


def render_annotated_photos(
    photo_paths: list,
    out_dir: str,
    *,
    model_file: str = "",
    conf: float = 0.25,
    min_conf: float = 0.38,
    imgsz: int = 1280,
    max_photos: int = 12,
    hsv_threshold: float = 0.012,
    use_heuristic: bool = True,
    only_with_hits: bool = True,
    skip_interior: bool = True,
    prefer_filenames: set[str] | None = None,
    damage_report: Optional[dict] = None,
    glm_only: bool = False,
) -> list[str]:
    paths = [p for p in photo_paths if p and os.path.isfile(p)]
    if prefer_filenames:
        preferred = [
            p for p in paths if os.path.basename(p) in prefer_filenames
        ]
        if preferred:
            paths = preferred
    paths = paths[: max(1, max_photos)]
    if not paths:
        return []

    report_ok = bool(damage_report and damage_report.get("ok"))
    glm_only = glm_only or (
        report_ok and damage_report.get("engine") == "glm_boxes"
    )

    model = None
    names = {}
    if not glm_only and model_file:
        try:
            model = _load_model(model_file)
            names = getattr(model, "names", {}) or {}
        except RuntimeError:
            if not report_ok:
                return []

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for path in paths:
        plotted = None
        report_draw = report_ok
        row = _per_photo_row(damage_report, path) if report_draw else None
        if report_draw:
            plotted = _annotate_photo_from_report(path, damage_report)
        if plotted is None and model is not None and not (row and row.get("glm_checked")):
            plotted = _annotate_photo_bgr(
                path,
                model,
                names,
                conf,
                imgsz,
                min_conf,
                hsv_threshold=hsv_threshold,
                use_heuristic=use_heuristic and not report_draw,
                skip_interior=skip_interior,
            )
        if plotted is None:
            if only_with_hits:
                continue
            try:
                from PIL import Image
                import cv2

                plotted = cv2.cvtColor(
                    np.array(Image.open(path).convert("RGB")),
                    cv2.COLOR_RGB2BGR,
                )
            except OSError:
                continue
        base = os.path.splitext(os.path.basename(path))[0]
        target = os.path.join(out_dir, f"{base}_damage.jpg")
        if _imwrite_bgr(target, plotted):
            saved.append(target)
    return saved


def damage_block_html(report: dict) -> str:
    if not report:
        return "<i>Анализ не выполнялся</i>"
    if not report.get("ok"):
        return f"<i>{report.get('error', 'анализ недоступен')}</i>"
    return report.get("summary_html") or "<i>нет данных</i>"