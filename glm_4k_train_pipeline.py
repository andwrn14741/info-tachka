# -*- coding: utf-8 -*-
"""
Пайплайн обучения: images_4k$ → GLM-боксы → YOLO → сверка GLM/YOLO → графики.

Этапы:
  1) label_all_with_glm — все кадры 4K (с resume в manifest.json)
  2) sync_hitl_dataset_from_4k_glm — datasets/car_rust_hitl
  3) обучение YOLO (rust_train_studio / Ultralytics)
  4) compare_yolo_with_glm — превью и метрики IoU
  5) plot_training_curves — PNG из results.csv
"""

from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime
from typing import Callable, Optional

from rust_hitl_core import (
    BASE_DIR,
    CLASS_ID,
    CLASS_NAME,
    DATA_YAML,
    HITL_ROOT,
    HITL_SEED,
    IMAGES_4K,
    IMAGE_EXTS,
    LABEL_NMS_IOU,
    dedupe_yolo_lines,
    list_image_paths,
    read_image_bgr,
    train_imgsz,
    _write_data_yaml,
)

GLM_4K_LABEL_RUN = os.path.join(BASE_DIR, "runs", "glm_4k_label")
GLM_4K_LABELS_DIR = os.path.join(HITL_ROOT, "labels_glm_4k")
GLM_4K_MANIFEST = os.path.join(GLM_4K_LABEL_RUN, "manifest.json")
GLM_4K_PREVIEW_DIR = os.path.join(GLM_4K_LABEL_RUN, "preview")
RUN_DIR_GLM_4K = os.path.join(BASE_DIR, "runs", "glm_4k_train")
RUN_NAME_GLM_4K = "train"
GLM_YOLO_COMPARE_DIR = os.path.join(BASE_DIR, "runs", "glm_yolo_compare")
COMPARE_PREVIEW_DIR = os.path.join(GLM_YOLO_COMPARE_DIR, "preview")

LogFn = Optional[Callable[[str], None]]


def _log(fn: LogFn, msg: str) -> None:
    if fn:
        fn(msg)


def _load_dotenv() -> None:
    path = os.path.join(BASE_DIR, ".env")
    if not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
    except OSError:
        pass


def _image_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def boxes_to_yolo_lines(boxes: list[dict], iw: int, ih: int) -> list[str]:
    lines: list[str] = []
    for b in boxes or []:
        try:
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        cx = (x1 + x2) / 2.0 / iw
        cy = (y1 + y2) / 2.0 / ih
        nw = (x2 - x1) / iw
        nh = (y2 - y1) / ih
        lines.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return dedupe_yolo_lines(lines, iw, ih, LABEL_NMS_IOU)


def _read_yolo_label(path: str) -> list[str]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def _load_manifest() -> dict:
    if os.path.isfile(GLM_4K_MANIFEST):
        try:
            with open(GLM_4K_MANIFEST, encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    return {"version": 1, "images": {}, "stats": {}}


def _save_manifest(manifest: dict) -> None:
    os.makedirs(os.path.dirname(GLM_4K_MANIFEST), exist_ok=True)
    manifest["updated"] = datetime.now().isoformat(timespec="seconds")
    with open(GLM_4K_MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)


def _draw_preview(path: str, boxes: list[dict], out_path: str) -> None:
    try:
        import cv2
    except ImportError:
        return
    im = read_image_bgr(path)
    if im is None:
        return
    for b in boxes or []:
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.putText(
            im,
            f"GLM {float(b.get('confidence', 0)):.2f}",
            (x1, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 140, 255),
            1,
        )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imencode(".jpg", im)[1].tofile(out_path)


def label_all_with_glm(
    *,
    image_dir: str | None = None,
    log: LogFn = None,
    timeout: int = 130,
    max_images: int = 0,
    redo: bool = False,
    preview_every: int = 0,
) -> dict:
    """
    Прогон GLM по всем фото 4K. max_images=0 — без лимита. Пропуск уже готовых (resume).
    """
    _load_dotenv()
    from damage_llm import detect_rust_boxes_glm, llm_available

    if not llm_available():
        return {"ok": False, "error": "нет llm_api в .env"}

    root = image_dir or IMAGES_4K
    paths = list_image_paths(root)
    if not paths:
        return {"ok": False, "error": f"нет изображений в {root}"}
    if max_images > 0:
        paths = paths[:max_images]

    os.makedirs(GLM_4K_LABELS_DIR, exist_ok=True)
    manifest = _load_manifest()
    images_map: dict = manifest.setdefault("images", {})

    done = skipped = errors = 0
    boxes_total = 0
    total = len(paths)

    for i, path in enumerate(paths, 1):
        name = os.path.basename(path)
        stem, _ = os.path.splitext(name)
        lbl_path = os.path.join(GLM_4K_LABELS_DIR, f"{stem}.txt")

        if not redo and images_map.get(name, {}).get("status") == "ok":
            skipped += 1
            if i == 1 or i % 100 == 0 or i == total:
                _log(log, f"GLM разметка: {i}/{total} (пропуск resume {skipped})")
            continue

        try:
            res = detect_rust_boxes_glm(path, timeout=timeout)
        except Exception as exc:
            errors += 1
            images_map[name] = {"status": "error", "error": str(exc)[:200]}
            _save_manifest(manifest)
            continue

        if not res.get("ok"):
            errors += 1
            images_map[name] = {
                "status": "error",
                "error": (res.get("error") or "glm")[:200],
            }
            _save_manifest(manifest)
            continue

        iw, ih = _image_size(path)
        boxes = res.get("boxes") or []
        lines = boxes_to_yolo_lines(boxes, iw, ih)
        with open(lbl_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))

        images_map[name] = {
            "status": "ok",
            "rust": bool(res.get("rust_on_body")),
            "boxes": len(boxes),
            "lines": len(lines),
            "shot": res.get("shot_type") or "",
        }
        boxes_total += len(lines)
        done += 1

        if preview_every > 0 and (done <= 5 or done % preview_every == 0):
            prev = os.path.join(GLM_4K_PREVIEW_DIR, f"{stem}.jpg")
            _draw_preview(path, boxes, prev)

        if i == 1 or i % 25 == 0 or i == total:
            _log(log, f"GLM разметка: {i}/{total} | новых {done} | боксов {boxes_total} | ошибок {errors}")
            _save_manifest(manifest)

    stats = {
        "total_listed": total,
        "newly_labeled": done,
        "skipped_resume": skipped,
        "errors": errors,
        "box_lines": boxes_total,
    }
    manifest["stats"] = stats
    _save_manifest(manifest)
    return {"ok": True, **stats, "labels_dir": GLM_4K_LABELS_DIR, "manifest": GLM_4K_MANIFEST}


def sync_hitl_dataset_from_4k_glm(*, val_ratio: float = 0.15, log: LogFn = None) -> dict:
    """Собирает car_rust_hitl из images_4k$ + labels_glm_4k (train/val split)."""
    if not os.path.isdir(IMAGES_4K):
        return {"ok": False, "error": f"нет {IMAGES_4K}"}
    if not os.path.isdir(GLM_4K_LABELS_DIR):
        return {"ok": False, "error": f"сначала GLM-разметка ({GLM_4K_LABELS_DIR})"}

    paths = list_image_paths(IMAGES_4K)
    if not paths:
        return {"ok": False, "error": "пустая images_4k$"}

    stems_boxes: list[tuple[int, str, str]] = []
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        lbl = os.path.join(GLM_4K_LABELS_DIR, f"{stem}.txt")
        n = len(_read_yolo_label(lbl))
        stems_boxes.append((n, stem, path))

    rng = random.Random(HITL_SEED)
    val_n = max(1, int(len(paths) * val_ratio))
    ranked = sorted(stems_boxes, key=lambda t: (t[0], t[1]))
    val_stems: set[str] = set()
    step = len(ranked) / val_n
    for i in range(val_n):
        idx = min(len(ranked) - 1, int((i + 0.5) * step))
        val_stems.add(ranked[idx][1])
    while len(val_stems) < val_n:
        val_stems.add(rng.choice([s[1] for s in ranked]))

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(HITL_ROOT, sub), exist_ok=True)

    def _link_or_copy(src: str, dst: str) -> None:
        if os.path.isfile(dst):
            try:
                if os.path.samefile(src, dst):
                    return
            except OSError:
                pass
        try:
            os.remove(dst)
        except OSError:
            pass
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    total_n = len(stems_boxes)
    train_n = val_n_count = box_count = 0
    for i, (n_boxes, stem, src) in enumerate(stems_boxes, start=1):
        split = "val" if stem in val_stems else "train"
        if split == "val":
            val_n_count += 1
        else:
            train_n += 1
        dst_img = os.path.join(HITL_ROOT, "images", split, f"{stem}.jpg")
        _link_or_copy(src, dst_img)
        lbl_src = os.path.join(GLM_4K_LABELS_DIR, f"{stem}.txt")
        lbl_dst = os.path.join(HITL_ROOT, "labels", split, f"{stem}.txt")
        if os.path.isfile(lbl_src):
            shutil.copy2(lbl_src, lbl_dst)
        else:
            open(lbl_dst, "w", encoding="utf-8").close()
        box_count += n_boxes
        if i == 1 or i % 500 == 0 or i == total_n:
            _log(log, f"Сбор датасета: {i}/{total_n} (train {train_n}, val {val_n_count})")

    _write_data_yaml()
    msg = (
        f"Датасет 4K+GLM: train={train_n}, val={val_n_count}, "
        f"боксов в метках≈{box_count}, yaml={DATA_YAML}"
    )
    _log(log, msg)
    return {
        "ok": True,
        "train": train_n,
        "val": val_n_count,
        "boxes": box_count,
        "data_yaml": DATA_YAML,
    }


def glm_4k_best_weights() -> str:
    return os.path.join(RUN_DIR_GLM_4K, RUN_NAME_GLM_4K, "weights", "best.pt")


def glm_4k_last_weights() -> str:
    return os.path.join(RUN_DIR_GLM_4K, RUN_NAME_GLM_4K, "weights", "last.pt")


def glm_4k_results_csv() -> str:
    return os.path.join(RUN_DIR_GLM_4K, RUN_NAME_GLM_4K, "results.csv")


def base_train_params_glm_4k(epochs: int = 1) -> dict:
    from rust_hitl_core import HITL_TRAIN_EXTRA, base_train_params

    kw = dict(base_train_params(epochs))
    kw["project"] = RUN_DIR_GLM_4K
    kw["name"] = RUN_NAME_GLM_4K
    kw["exist_ok"] = True
    return kw


def _yolo_lines_to_xyxy(lines: list[str], iw: int, ih: int) -> list[tuple[float, float, float, float]]:
    out = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        try:
            cx, cy, nw, nh = map(float, parts[1:])
        except ValueError:
            continue
        x1 = (cx - nw / 2) * iw
        y1 = (cy - nh / 2) * ih
        x2 = (cx + nw / 2) * iw
        y2 = (cy + nh / 2) * ih
        out.append((x1, y1, x2, y2))
    return out


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1e-9)


def compare_yolo_with_glm(
    weights: str | None = None,
    *,
    image_dir: str | None = None,
    log: LogFn = None,
    max_images: int = 0,
    preview_limit: int = 80,
    iou_match: float = 0.35,
) -> dict:
    """Сверка предсказаний YOLO с метками GLM на том же наборе 4K."""
    import cv2
    from ultralytics import YOLO

    from rust_infer_filters import (
        DEFAULT_IOU,
        DEFAULT_MAX_DET,
        extract_filtered_detections,
        hitl_confidence_floor,
    )

    w = weights or (glm_4k_best_weights() if os.path.isfile(glm_4k_best_weights()) else "")
    if not w or not os.path.isfile(w):
        return {"ok": False, "error": "нет весов YOLO (сначала обучение glm_4k_train)"}

    root = image_dir or IMAGES_4K
    paths = list_image_paths(root)
    if max_images > 0:
        paths = paths[:max_images]

    os.makedirs(COMPARE_PREVIEW_DIR, exist_ok=True)
    model = YOLO(w)
    floor = hitl_confidence_floor(0.08, 0.12)
    imgsz = train_imgsz()

    matched_g = matched_y = extra_g = extra_y = photos_g = photos_y = 0
    previews = 0

    for i, path in enumerate(paths, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        glm_lbl = os.path.join(GLM_4K_LABELS_DIR, f"{stem}.txt")
        glm_lines = _read_yolo_label(glm_lbl)
        im = read_image_bgr(path)
        if im is None:
            continue
        ih, iw = im.shape[:2]
        glm_boxes = _yolo_lines_to_xyxy(glm_lines, iw, ih)

        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        results = model.predict(
            source=im,
            conf=min(0.08, floor),
            iou=DEFAULT_IOU,
            max_det=50,
            agnostic_nms=True,
            imgsz=imgsz,
            verbose=False,
        )
        yolo_boxes = []
        if results:
            dets = extract_filtered_detections(
                results[0], rgb, min_score=floor, iou=DEFAULT_IOU, max_det=DEFAULT_MAX_DET,
            )
            for d in dets:
                x1, y1, x2, y2 = d["xyxy"]
                yolo_boxes.append((float(x1), float(y1), float(x2), float(y2)))

        if glm_boxes:
            photos_g += 1
        if yolo_boxes:
            photos_y += 1

        used_y = set()
        for gb in glm_boxes:
            best_j, best_iou = -1, 0.0
            for j, yb in enumerate(yolo_boxes):
                if j in used_y:
                    continue
                iou = _iou(gb, yb)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= iou_match:
                matched_g += 1
                matched_y += 1
                used_y.add(best_j)
            else:
                extra_g += 1
        for j, yb in enumerate(yolo_boxes):
            if j not in used_y:
                extra_y += 1

        if previews < preview_limit and (glm_boxes or yolo_boxes):
            vis = im.copy()
            for gb in glm_boxes:
                x1, y1, x2, y2 = map(int, gb)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (80, 255, 80), 2)
            for yb in yolo_boxes:
                x1, y1, x2, y2 = map(int, yb)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 160, 0), 2)
            out = os.path.join(COMPARE_PREVIEW_DIR, f"{stem}.jpg")
            cv2.imencode(".jpg", vis)[1].tofile(out)
            previews += 1

        if i == 1 or i % 200 == 0 or i == len(paths):
            _log(log, f"Сверка: {i}/{len(paths)}")

    summary = {
        "ok": True,
        "images": len(paths),
        "photos_glm": photos_g,
        "photos_yolo": photos_y,
        "matched_pairs": matched_g,
        "glm_only_boxes": extra_g,
        "yolo_only_boxes": extra_y,
        "preview_dir": COMPARE_PREVIEW_DIR,
        "previews_saved": previews,
    }
    os.makedirs(GLM_YOLO_COMPARE_DIR, exist_ok=True)
    with open(os.path.join(GLM_YOLO_COMPARE_DIR, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    _log(
        log,
        f"Сверка: совпало {matched_g}, только GLM {extra_g}, только YOLO {extra_y} | превью {previews}",
    )
    return summary


def plot_training_curves(out_path: str | None = None) -> dict:
    """График mAP и loss из results.csv обучения glm_4k_train."""
    csv_path = glm_4k_results_csv()
    if not os.path.isfile(csv_path):
        return {"ok": False, "error": f"нет {csv_path}"}
    try:
        import pandas as pd
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"ok": False, "error": f"нужны pandas/matplotlib: {exc}"}

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    out = out_path or os.path.join(RUN_DIR_GLM_4K, RUN_NAME_GLM_4K, "training_curves.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    x = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)

    ax = axes[0]
    for col, label in (
        ("metrics/mAP50(B)", "mAP50"),
        ("metrics/mAP50-95(B)", "mAP50-95"),
    ):
        if col in df.columns:
            ax.plot(x, df[col], label=label)
    ax.set_ylabel("mAP")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_title("GLM→YOLO обучение (4K)")

    ax2 = axes[1]
    for col, label in (
        ("train/box_loss", "train box"),
        ("val/box_loss", "val box"),
    ):
        if col in df.columns:
            ax2.plot(x, df[col], label=label)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("loss")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return {"ok": True, "png": out, "epochs": int(len(df))}


def manifest_stats() -> dict:
    m = _load_manifest()
    st = m.get("stats") or {}
    images = m.get("images") or {}
    ok_n = sum(1 for v in images.values() if isinstance(v, dict) and v.get("status") == "ok")
    return {"manifest": GLM_4K_MANIFEST, "labeled_ok": ok_n, "stats": st}