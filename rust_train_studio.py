# -*- coding: utf-8 -*-
"""
HITL-студия: эпохи до резкого падения mAP/mAP50 → сверка → правки → снова обучение.
Основной цикл: GLM размечает images_4k$ → YOLO учится → сверка (зелёный GLM / синий YOLO).
Классический HITL (manual) — вкладки 1–4. Прогон 4K YOLO-only — вкладка 5 (legacy).

GPU-логика повторяет avby-скрипт:
  - общие гиперпараметры (base_train_params)
  - GPU/CPU-специфичные (GPU_EXTRA / CPU_EXTRA)
  - реальная проверка GPU через try_gpu_epoch() внутри воркера
  - fallback на CPU
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass

from PySide6.QtCore import Qt, QPointF, QRectF, QThread, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from rust_hitl_core import (
    BASE_DIR,
    DATA_YAML,
    HITL_ROOT,
    IMAGES_4K,
    REINFORCE_MASKS,
    APPROVED_MASKS,
    APPROVED_PRED_BOXES,
    RUN_DIR,
    HitlState,
    device_label,
    gpu_available,
    list_labeled_stems,
    list_manual_stems,
    probe_train_device,
    merged_label_lines,
    parse_latest_metrics,
    parse_best_metrics,
    metrics_flap_explanation,
    HITL_INFER_CONF,
    HITL_INFER_MIN_CONF,
    resolve_weights,
    list_image_paths,
    read_image_bgr,
    HITL_4K_INFER_DIR,
    HITL_4K_PRED_DIR,
    summarize_4k_infer,
    format_4k_infer_summary,
    sync_hitl_dataset,
    base_train_params,
    GPU_EXTRA,
    CPU_EXTRA,
    try_gpu_epoch,
    last_weights_path,
    best_weights_path,
    publish_hitl_weights,
    train_imgsz,
    DEFAULT_YOLO,
    YOLO_MODEL_LABEL,
    TRAIN_MAX_EPOCHS,
    TRAIN_MIN_EPOCHS,
    METRIC_MAP50,
    METRIC_MAP,
    should_stop_on_map_sharp_drop,
    parse_results_last_row,
    reset_hitl_training_dir,
    purge_legacy_models,
    HITL_VAL_TARGET,
    HITL_VAL_ALL,
    hitl_finetune_overrides,
    dedupe_yolo_lines,
    LABEL_NMS_IOU,
)

PRED_CACHE = os.path.join(RUN_DIR, "hitl_val_preview")


# ============================================================
# YOLO-боксы
# ============================================================
@dataclass
class YoloBox:
    class_id: int
    rect: QRectF


def _rect_iou_px(a: QRectF, b: QRectF) -> float:
    ax2, ay2 = a.x() + a.width(), a.y() + a.height()
    bx2, by2 = b.x() + b.width(), b.y() + b.height()
    ix1, iy1 = max(a.x(), b.x()), max(a.y(), b.y())
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.width() * a.height() + b.width() * b.height() - inter
    return inter / max(union, 1e-9)


def nms_yolo_boxes(
    items: list[tuple[YoloBox, float]],
    iou_thr: float = 0.55,
    max_det: int = 32,
) -> list[YoloBox]:
    items = sorted(items, key=lambda t: t[1], reverse=True)
    kept: list[YoloBox] = []
    for box, _score in items:
        if len(kept) >= max_det:
            break
        if any(_rect_iou_px(box.rect, k.rect) >= iou_thr for k in kept):
            continue
        kept.append(box)
    return kept


def boxes_from_yolo_result(result, img_w: int, img_h: int) -> tuple[list[YoloBox], float]:
    """Боксы в пикселях + максимальный conf на кадре (с NMS)."""
    scored: list[tuple[YoloBox, float]] = []
    max_conf = 0.0
    det = getattr(result, "boxes", None)
    if det is None or len(det) == 0:
        return [], max_conf
    for box in det:
        score = float(box.conf.item()) if hasattr(box.conf, "item") else float(box.conf)
        max_conf = max(max_conf, score)
        xyxy = box.xyxy[0].tolist()
        x1, y1, x2, y2 = xyxy
        cid = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
        scored.append((YoloBox(cid, QRectF(x1, y1, x2 - x1, y2 - y1)), score))
    return nms_yolo_boxes(scored, iou_thr=0.58, max_det=28), max_conf


def dedupe_loaded_boxes(boxes: list[YoloBox], img_w: int, img_h: int) -> list[YoloBox]:
    if len(boxes) <= 1:
        return boxes
    lines = dedupe_yolo_lines(boxes_to_label_lines(boxes, img_w, img_h), img_w, img_h, LABEL_NMS_IOU)
    out: list[YoloBox] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, nw, nh = map(float, parts[1:5])
        x = (cx - nw / 2) * img_w
        y = (cy - nh / 2) * img_h
        out.append(YoloBox(0, QRectF(x, y, nw * img_w, nh * img_h)))
    return out


def rect_to_yolo_line(rect: QRectF, img_w: int, img_h: int) -> str:
    cx = (rect.x() + rect.width() / 2) / img_w
    cy = (rect.y() + rect.height() / 2) / img_h
    nw = rect.width() / img_w
    nh = rect.height() / img_h
    return f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def boxes_to_label_lines(boxes: list[YoloBox], img_w: int, img_h: int) -> list[str]:
    return [rect_to_yolo_line(b.rect, img_w, img_h) for b in boxes]


def load_boxes(label_file: str, img_w: int, img_h: int) -> list[YoloBox]:
    if not os.path.isfile(label_file) or img_w <= 0:
        return []
    with open(label_file, "r", encoding="utf-8") as handle:
        return load_boxes_from_lines(
            [ln for ln in handle if ln.strip()], img_w, img_h,
        )


def load_boxes_from_lines(lines: list[str], img_w: int, img_h: int) -> list[YoloBox]:
    if img_w <= 0:
        return []
    boxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, nw, nh = map(float, parts[1:])
        w, h = nw * img_w, nh * img_h
        x = cx * img_w - w / 2
        y = cy * img_h - h / 2
        boxes.append(YoloBox(cid, QRectF(x, y, w, h)))
    return boxes


# ============================================================
# Воркеры
# ============================================================
class GpuProbeWorker(QThread):
    """Полная проба GPU (реальный try_gpu_epoch), как try_gpu() в avby."""
    done = Signal(object, str, bool)

    def run(self):
        device, message, on_gpu = probe_train_device(quick=True)
        self.done.emit(device, message, on_gpu)


class TrainEpochWorker(QThread):
    log = Signal(str)
    epoch_progress = Signal(int, float, float, float, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        weights: str,
        device: int,
        max_epochs: int = TRAIN_MAX_EPOCHS,
        *,
        train_params_fn=None,
        weights_best_fn=None,
        weights_last_fn=None,
    ):
        super().__init__()
        self.weights = weights
        self.device = device
        self.max_epochs = max(1, max_epochs)
        self.train_params_fn = train_params_fn
        self.weights_best_fn = weights_best_fn
        self.weights_last_fn = weights_last_fn
        self.actual_device: str = "CPU"
        self.epochs_completed: int = 0
        self.stop_reason: str = ""
        self._finetune_phase = False
        self._stop_requested = False
        self._trainer = None

    def request_stop(self, reason: str = "остановлено пользователем"):
        self._stop_requested = True
        self.stop_reason = reason
        trainer = self._trainer
        if trainer is not None:
            trainer.stop = True

    def run(self):
        try:
            from ultralytics import YOLO

            weights = self.weights
            self.log.emit(f"Загрузка весов: {weights}")
            model = YOLO(weights)
            n_params = sum(p.numel() for p in model.model.parameters())
            if n_params < 5_000_000 and DEFAULT_YOLO.startswith("yolo26"):
                self.log.emit(
                    f"Обнаружена старая модель (~{n_params/1e6:.1f}M параметров), "
                    f"не YOLO26 — переключаюсь на {DEFAULT_YOLO}"
                )
                weights = DEFAULT_YOLO
                model = YOLO(weights)

            gpu_ok = gpu_available() and try_gpu_epoch()
            if gpu_ok:
                self.actual_device = "GPU"
                self.log.emit("GPU: predict-проверка прошла ✓")
            else:
                self.actual_device = "CPU"
                self.log.emit("GPU недоступен — fallback на CPU")

            map50_hist: list[float] = []
            map_hist: list[float] = []
            prec_hist: list[float] = []
            rec_hist: list[float] = []
            stop_holder: list[str] = []

            def on_fit_epoch_end(trainer):
                self._trainer = trainer
                if self._stop_requested:
                    if not stop_holder:
                        stop_holder.append(self.stop_reason or "остановлено пользователем")
                    trainer.stop = True
                    return
                metrics = trainer.metrics or {}
                m50 = float(metrics.get(METRIC_MAP50) or metrics.get("mAP50") or 0)
                m_all = float(metrics.get(METRIC_MAP) or metrics.get("mAP") or 0)
                ep = int(trainer.epoch) + 1
                snap = parse_results_last_row()
                if snap:
                    ep = int(snap.get("epoch", ep))
                    if m50 == 0:
                        m50 = float(snap.get(METRIC_MAP50, 0) or 0)
                    if m_all == 0:
                        m_all = float(snap.get(METRIC_MAP, 0) or 0)
                prec = float(
                    metrics.get("metrics/precision(B)")
                    or snap.get("metrics/precision(B)", 0)
                    or 0
                )
                rec = float(
                    metrics.get("metrics/recall(B)") or snap.get("metrics/recall(B)", 0) or 0
                )
                map50_hist.append(m50)
                map_hist.append(m_all)
                prec_hist.append(prec)
                rec_hist.append(rec)
                peak50 = max(map50_hist)
                extra = ""
                if snap:
                    parts = []
                    for key, label in (
                        ("train/box_loss", "train_box"),
                        ("val/box_loss", "val_box"),
                        ("metrics/precision(B)", "P"),
                        ("metrics/recall(B)", "R"),
                    ):
                        if key in snap:
                            parts.append(f"{label}={snap[key]:.4f}")
                    if parts:
                        extra = " | " + ", ".join(parts)
                detail = (
                    f"эп.{ep}/{self.max_epochs}: mAP50={m50:.4f}, mAP={m_all:.4f}, "
                    f"пик mAP50={peak50:.4f}{extra}"
                )
                self.epoch_progress.emit(ep, m50, m_all, peak50, detail)
                ok, reason = should_stop_on_map_sharp_drop(
                    map50_hist,
                    map_hist,
                    prec_hist,
                    rec_hist,
                    finetune=getattr(self, "_finetune_phase", False),
                )
                if ok:
                    stop_holder.append(reason)
                    trainer.stop = True

            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

            if self.train_params_fn:
                kwargs = self.train_params_fn(epochs=self.max_epochs)
            else:
                kwargs = base_train_params(epochs=self.max_epochs)
            kwargs.update(GPU_EXTRA if gpu_ok else CPU_EXTRA)
            finetune_kw = hitl_finetune_overrides(weights)
            self._finetune_phase = bool(finetune_kw)
            kwargs.update(finetune_kw)
            kwargs["resume"] = False
            kwargs["verbose"] = False
            if finetune_kw:
                self.log.emit(
                    f"Fine-tune: lr0={kwargs.get('lr0')}, mosaic={kwargs.get('mosaic')}, "
                    f"база={os.path.basename(weights)} (стоп mAP мягче, пик с эп.4+)"
                )

            if not os.path.isfile(DATA_YAML):
                self.failed.emit(f"Нет {DATA_YAML} — сначала соберите датасет")
                return

            self.log.emit(
                f"Старт до {self.max_epochs} эпох на {self.actual_device} "
                f"(стоп при резком падении mAP50+mAP, мин. {TRAIN_MIN_EPOCHS} эп.) | "
                f"model={os.path.basename(weights)} | "
                f"batch={kwargs['batch']}, imgsz={kwargs['imgsz']}, lr0={kwargs['lr0']}, "
                f"mosaic={kwargs['mosaic']}, amp={kwargs['amp']}"
            )
            model.train(**kwargs)

            self.epochs_completed = len(map50_hist)
            if stop_holder:
                self.stop_reason = stop_holder[0]
                self.log.emit(f"Остановка: {self.stop_reason}")
            elif self.epochs_completed >= self.max_epochs:
                self.stop_reason = f"достигнут лимит {self.max_epochs} эпох"
                self.log.emit(self.stop_reason)
            else:
                self.stop_reason = "обучение завершено"

            best = (self.weights_best_fn or best_weights_path)()
            last = (self.weights_last_fn or last_weights_path)()
            out = best if os.path.isfile(best) else last
            if not os.path.isfile(out):
                self.failed.emit(f"Не найдены веса после обучения: {last}")
                return
            self.finished_ok.emit(out)
        except Exception as exc:
            self.failed.emit(str(exc))


def _filtered_pred_on_bgr(model, im_bgr, device, imgsz: int, conf: float, min_score: float):
    """Инференс + постфильтры (без салона/фона/поворотников)."""
    import cv2
    import numpy as np

    from rust_infer_filters import (
        DEFAULT_IOU,
        DEFAULT_MAX_DET,
        detections_to_yolo_lines,
        draw_detections_bgr,
        extract_filtered_detections,
        hitl_confidence_floor,
        should_skip_rust_frame,
    )

    rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
    ih, iw = im_bgr.shape[:2]
    if should_skip_rust_frame(rgb):
        return [], im_bgr, 0.0
    floor = hitl_confidence_floor(conf, min_score)
    results = model.predict(
        source=im_bgr,
        device=device,
        imgsz=imgsz,
        conf=min(conf, floor),
        iou=DEFAULT_IOU,
        max_det=50,
        agnostic_nms=True,
        verbose=False,
    )
    if not results:
        return [], im_bgr, 0.0
    dets = extract_filtered_detections(
        results[0], rgb, min_score=floor, iou=DEFAULT_IOU, max_det=DEFAULT_MAX_DET,
    )
    max_conf = max((d["score"] for d in dets), default=0.0)
    vis = draw_detections_bgr(im_bgr, dets) if dets else im_bgr
    return detections_to_yolo_lines(dets, iw, ih), vis, max_conf


class GlmLabel4kWorker(QThread):
    log = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, *, max_images: int = 0, redo: bool = False):
        super().__init__()
        self.max_images = max_images
        self.redo = redo

    def run(self):
        from glm_4k_train_pipeline import label_all_with_glm

        try:
            r = label_all_with_glm(
                max_images=self.max_images,
                redo=self.redo,
                preview_every=50,
                log=lambda m: self.log.emit(m),
            )
            if r.get("ok"):
                self.finished_ok.emit(r)
            else:
                self.failed.emit(r.get("error", "ошибка GLM"))
        except Exception as exc:
            self.failed.emit(str(exc))


class GlmCompare4kWorker(QThread):
    log = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, weights: str, max_images: int = 0):
        super().__init__()
        self.weights = weights
        self.max_images = max_images

    def run(self):
        from glm_4k_train_pipeline import compare_yolo_with_glm

        try:
            r = compare_yolo_with_glm(
                self.weights,
                max_images=self.max_images,
                log=lambda m: self.log.emit(m),
            )
            if r.get("ok"):
                self.finished_ok.emit(r)
            else:
                self.failed.emit(r.get("error", "ошибка сверки"))
        except Exception as exc:
            self.failed.emit(str(exc))


class PredictWorker(QThread):
    log = Signal(str)
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(self, weights: str, image_dir: str, out_dir: str, device: int):
        super().__init__()
        self.weights = weights
        self.image_dir = image_dir
        self.out_dir = out_dir
        self.device = device

    def run(self):
        try:
            from ultralytics import YOLO

            save_dir = os.path.join(self.out_dir, "pred")
            labels_dir = os.path.join(save_dir, "labels")
            os.makedirs(labels_dir, exist_ok=True)
            paths = list_image_paths(self.image_dir)
            if not paths:
                raise FileNotFoundError(f"Нет изображений в {self.image_dir}")

            model = YOLO(self.weights)
            imgsz = train_imgsz()
            self.log.emit(f"Предсказание: {len(paths)} файлов ({self.image_dir})")
            kw = dict(
                device=self.device,
                imgsz=imgsz,
                conf=0.01,
                iou=0.5,
                max_det=100,
                verbose=False,
            )
            ok = 0
            for i, path in enumerate(paths, 1):
                im = read_image_bgr(path)
                if im is None:
                    self.log.emit(f"Пропуск (не прочитано): {os.path.basename(path)}")
                    continue
                stem = os.path.splitext(os.path.basename(path))[0]
                for result in model.predict(source=im, save=False, stream=False, **kw):
                    result.path = path
                    result.save(os.path.join(save_dir, f"{stem}.jpg"))
                    result.save_txt(os.path.join(labels_dir, f"{stem}.txt"), save_conf=False)
                ok += 1
                if i == 1 or i % 25 == 0 or i == len(paths):
                    self.log.emit(f"  … {i}/{len(paths)} (успешно {ok})")
            if ok == 0:
                raise RuntimeError(
                    "Ни одно изображение не декодировалось. "
                    "Проверьте формат (часто AVIF с расширением .jpg — теперь читается через Pillow)."
                )
            stats = summarize_4k_infer(save_dir)
            summary_path = os.path.join(self.out_dir, "summary.txt")
            with open(summary_path, "w", encoding="utf-8") as fh:
                fh.write(format_4k_infer_summary(stats))
                fh.write("\n")
            self.log.emit(format_4k_infer_summary(stats))
            self.finished_ok.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


# ============================================================
# Канвас
# ============================================================
class ReviewCanvas(QWidget):
    """GT, pred, кисть пропусков (красный) и подтверждение модели (жёлтый)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self._pixmap: QPixmap | None = None
        self._pred: QPixmap | None = None
        self._img_w = 0
        self._img_h = 0
        self._gt: list[YoloBox] = []
        self._pred_boxes: list[YoloBox] = []
        self._approved_pred_boxes: list[YoloBox] = []
        self._overlay = QImage()
        self._overlay_approve = QImage()
        self._scale = 1.0
        self._offset = QPointF(0, 0)
        self._brush_mode = False
        self._brush_role = "miss"  # miss | approve
        self._brushing = False
        self._brush_radius = 18
        self._last_pt: QPointF | None = None

    def set_brush_mode(self, on: bool):
        self._brush_mode = on
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.PointingHandCursor)

    def set_brush_role(self, role: str):
        self._brush_role = role if role in ("miss", "approve") else "miss"
        self.update()

    def set_brush_size(self, radius: int):
        self._brush_radius = max(4, radius)

    def load_scene(
        self,
        pixmap: QPixmap,
        gt_boxes: list[YoloBox],
        pred_boxes: list[YoloBox],
        mask_path: str | None,
        overlay_image: QImage | None = None,
        approve_mask_path: str | None = None,
        approve_overlay_image: QImage | None = None,
        approved_pred_boxes: list[YoloBox] | None = None,
    ):
        self._pixmap = pixmap
        self._pred = None
        self._img_w = pixmap.width()
        self._img_h = pixmap.height()
        self._gt = gt_boxes
        self._pred_boxes = pred_boxes
        self._approved_pred_boxes = list(approved_pred_boxes or [])
        if overlay_image is not None and not overlay_image.isNull():
            self._overlay = overlay_image.convertToFormat(QImage.Format.Format_ARGB32)
        else:
            self._overlay = QImage(self._img_w, self._img_h, QImage.Format.Format_ARGB32)
            self._overlay.fill(0)
            if mask_path and os.path.isfile(mask_path):
                loaded = QImage(mask_path)
                if not loaded.isNull():
                    self._overlay = loaded.convertToFormat(QImage.Format.Format_ARGB32)
        if approve_overlay_image is not None and not approve_overlay_image.isNull():
            self._overlay_approve = approve_overlay_image.convertToFormat(QImage.Format.Format_ARGB32)
        else:
            self._overlay_approve = QImage(self._img_w, self._img_h, QImage.Format.Format_ARGB32)
            self._overlay_approve.fill(0)
            if approve_mask_path and os.path.isfile(approve_mask_path):
                loaded = QImage(approve_mask_path)
                if not loaded.isNull():
                    self._overlay_approve = loaded.convertToFormat(QImage.Format.Format_ARGB32)
        self._update_transform()
        self.update()

    @staticmethod
    def overlay_has_paint(overlay: QImage) -> bool:
        if overlay.isNull():
            return False
        step = max(4, min(overlay.width(), overlay.height()) // 64)
        for y in range(0, overlay.height(), step):
            for x in range(0, overlay.width(), step):
                if overlay.pixelColor(x, y).alpha() > 12:
                    return True
        return False

    def overlay_path(self, stem: str) -> str:
        return os.path.join(REINFORCE_MASKS, f"{stem}.png")

    def approve_overlay_path(self, stem: str) -> str:
        return os.path.join(APPROVED_MASKS, f"{stem}.png")

    def save_overlay(self, stem: str):
        os.makedirs(REINFORCE_MASKS, exist_ok=True)
        path = self.overlay_path(stem)
        if not self._overlay.save(path, "PNG"):
            raise OSError(f"Не удалось сохранить маску: {path}")

    def save_approve_overlay(self, stem: str):
        os.makedirs(APPROVED_MASKS, exist_ok=True)
        path = self.approve_overlay_path(stem)
        if not self._overlay_approve.save(path, "PNG"):
            raise OSError(f"Не удалось сохранить маску: {path}")

    def clear_overlay(self):
        if not self._overlay.isNull():
            self._overlay.fill(0)
        if self._brush_role == "miss":
            self.update()

    def clear_approve_overlay(self):
        if not self._overlay_approve.isNull():
            self._overlay_approve.fill(0)
        if self._brush_role == "approve":
            self.update()

    def _update_transform(self):
        if not self._pixmap or self._pixmap.isNull():
            return
        margin = 8
        sx = (self.width() - margin * 2) / self._pixmap.width()
        sy = (self.height() - margin * 2) / self._pixmap.height()
        self._scale = min(sx, sy)
        dw = self._pixmap.width() * self._scale
        dh = self._pixmap.height() * self._scale
        self._offset = QPointF((self.width() - dw) / 2, (self.height() - dh) / 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_transform()
        self.update()

    def _to_image(self, pos: QPointF) -> QPointF:
        return QPointF(
            (pos.x() - self._offset.x()) / self._scale,
            (pos.y() - self._offset.y()) / self._scale,
        )

    def _active_overlay(self) -> QImage:
        return self._overlay_approve if self._brush_role == "approve" else self._overlay

    def _paint_stroke(self, a: QPointF, b: QPointF):
        layer = self._active_overlay()
        if layer.isNull():
            return
        painter = QPainter(layer)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._brush_role == "approve":
            color = QColor(255, 220, 40, 120)
        else:
            color = QColor(255, 40, 40, 110)
        pen = QPen(color, self._brush_radius * 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(a, b)
        painter.end()

    def _hit_pred_index(self, pt: QPointF) -> int | None:
        for i, box in enumerate(self._pred_boxes):
            if box.rect.contains(pt):
                return i
        return None

    def _is_pred_approved(self, box: YoloBox) -> bool:
        key = rect_to_yolo_line(box.rect, self._img_w, self._img_h)
        for ab in self._approved_pred_boxes:
            if rect_to_yolo_line(ab.rect, self._img_w, self._img_h) == key:
                return True
        return False

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pt = self._to_image(event.position())
        if not (0 <= pt.x() <= self._img_w and 0 <= pt.y() <= self._img_h):
            return
        if not self._brush_mode:
            idx = self._hit_pred_index(pt)
            if idx is not None:
                win = self.window()
                if hasattr(win, "on_toggle_approved_pred"):
                    win.on_toggle_approved_pred(idx)
            return
        self._brushing = True
        self._last_pt = pt
        self._paint_stroke(pt, pt)
        self.update()

    def mouseMoveEvent(self, event):
        if not self._brushing:
            return
        pt = self._to_image(event.position())
        pt.setX(max(0, min(self._img_w, pt.x())))
        pt.setY(max(0, min(self._img_h, pt.y())))
        if self._last_pt is not None:
            self._paint_stroke(self._last_pt, pt)
        self._last_pt = pt
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._brushing = False
            self._last_pt = None
            if self._brush_mode:
                layer = self._active_overlay()
                if ReviewCanvas.overlay_has_paint(layer):
                    win = self.window()
                    if hasattr(win, "on_overlay_edited"):
                        win.on_overlay_edited()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(45, 45, 48))
        if not self._pixmap:
            p.setPen(Qt.GlobalColor.white)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Выберите фото для сверки")
            return
        target = QRectF(
            self._offset.x(), self._offset.y(),
            self._img_w * self._scale, self._img_h * self._scale,
        )
        p.drawPixmap(target.toRect(), self._pixmap)
        for box in self._pred_boxes:
            if self._is_pred_approved(box):
                self._draw_box(p, box, QColor(255, 215, 50), "ok")
            else:
                self._draw_box(p, box, QColor(80, 200, 255), "pred")
        for box in self._gt:
            self._draw_box(p, box, QColor(80, 255, 120), "GT")
        if not self._overlay.isNull():
            p.drawImage(target, self._overlay)
        if not self._overlay_approve.isNull():
            p.drawImage(target, self._overlay_approve)
        p.setPen(QColor(255, 255, 255, 180))
        if not self._brush_mode:
            mode = "Клик по голубому боксу — подтвердить (золотой)"
        elif self._brush_role == "approve":
            mode = "Кисть: модель верна (жёлтый)"
        else:
            mode = "Кисть: пропуск (красный)"
        p.drawText(10, 22, mode)

    def _draw_box(self, painter: QPainter, box: YoloBox, color: QColor, _tag: str):
        r = box.rect
        wr = QRectF(
            r.x() * self._scale + self._offset.x(),
            r.y() * self._scale + self._offset.y(),
            r.width() * self._scale,
            r.height() * self._scale,
        )
        painter.setPen(QPen(color, 2))
        painter.drawRect(wr)


# ============================================================
# Главное окно
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Обучение ржавчины — HITL + подкрепление")
        self.resize(1280, 820)
        self.state = HitlState.load()
        self.worker: QThread | None = None
        self.review_items: list[tuple[str, str, str]] = []  # stem, split, img_path
        self.review_index = 0
        self._edit_stem: str | None = None
        self._overlay_pending: dict[str, QImage] = {}
        self._approve_overlay_pending: dict[str, QImage] = {}
        self._approved_boxes_pending: dict[str, list[YoloBox]] = {}
        self._overlay_dirty: set[str] = set()
        self._yolo_infer = None
        self._yolo_weights_path = ""
        self.device, self.device_message, self.train_on_gpu = probe_train_device(quick=True)
        self.gpu_label = QLabel()

        self.stack = QStackedWidget()
        self._build_pages()
        self.setCentralWidget(self.stack)

        tb = self.addToolBar("Шаги")
        for title, idx in (
            ("0. GLM→4K", 5),
            ("1. Подготовка", 0),
            ("2. Эпоха (GPU)", 1),
            ("3. Сверка", 2),
            ("4. Правки кистью", 3),
            ("5. Прогон 4K", 4),
        ):
            act = QAction(title, self)
            act.triggered.connect(lambda checked=False, i=idx: self._goto_page(i))
            tb.addAction(act)
        self.stack.currentChanged.connect(self._on_page_changed)

        self.statusBar().showMessage("Готово")
        self._update_device_labels()
        self._update_pred_conf_label()

    def _update_pred_conf_label(self):
        if not hasattr(self, "slider_pred_conf"):
            return
        v = self.slider_pred_conf.value() / 1000.0
        self.lbl_pred_conf.setText(f"{v:.3f}")

    def _on_pred_conf_changed(self, _value: int):
        self._update_pred_conf_label()
        row = self.list_review.currentRow()
        if row >= 0:
            self.on_review_select(row)

    def _invalidate_yolo_cache(self):
        self._yolo_infer = None
        self._yolo_weights_path = ""

    def _yolo_for_inference(self):
        weights = resolve_weights(self.state, prefer_best=True)
        if self._yolo_infer is not None and self._yolo_weights_path == weights:
            return self._yolo_infer
        from ultralytics import YOLO
        self._yolo_infer = YOLO(weights)
        self._yolo_weights_path = weights
        return self._yolo_infer

    def _live_pred_boxes(self, image_path: str, img_w: int, img_h: int) -> tuple[list[YoloBox], float]:
        conf = self.slider_pred_conf.value() / 1000.0 if hasattr(self, "slider_pred_conf") else HITL_INFER_CONF
        try:
            model = self._yolo_for_inference()
            dev = self.device if self.train_on_gpu else "cpu"
            results = model.predict(
                source=image_path,
                conf=max(conf, 0.12),
                iou=0.58,
                max_det=28,
                agnostic_nms=True,
                imgsz=train_imgsz(),
                device=dev,
                verbose=False,
            )
            if not results:
                return [], 0.0
            return boxes_from_yolo_result(results[0], img_w, img_h)
        except Exception as exc:
            self.statusBar().showMessage(f"Predict: {exc}", 8000)
            return self._pred_boxes_for_stem(os.path.splitext(os.path.basename(image_path))[0]), 0.0

    def _build_pages(self):
        self.stack.addWidget(self._page_setup())
        self.stack.addWidget(self._page_train())
        self.stack.addWidget(self._page_review())
        self.stack.addWidget(self._page_brush())
        self.stack.addWidget(self._page_infer())
        self.stack.addWidget(self._page_glm_4k_pipeline())
        self.stack.setCurrentIndex(5)

    def _page_glm_4k_pipeline(self) -> QWidget:
        from glm_4k_train_pipeline import (
            COMPARE_PREVIEW_DIR,
            GLM_4K_LABEL_RUN,
            GLM_YOLO_COMPARE_DIR,
            IMAGES_4K,
            RUN_DIR_GLM_4K,
            base_train_params_glm_4k,
            glm_4k_best_weights,
            glm_4k_last_weights,
            manifest_stats,
            plot_training_curves,
            sync_hitl_dataset_from_4k_glm,
        )

        self._glm4k_refs = {
            "base_train_params_glm_4k": base_train_params_glm_4k,
            "glm_4k_best_weights": glm_4k_best_weights,
            "glm_4k_last_weights": glm_4k_last_weights,
            "sync_hitl_dataset_from_4k_glm": sync_hitl_dataset_from_4k_glm,
            "plot_training_curves": plot_training_curves,
        }
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel(
            "<h2>GLM → YOLO на всём images_4k$</h2>"
            "<p>1) GLM размечает каждое фото (resume в manifest). "
            "2) Сборка датасета. 3) Обучение YOLO. 4) Сверка зелёный=GLM, оранжевый=YOLO. "
            "5) График из results.csv.</p>"
        ))
        layout.addWidget(QLabel(f"<code>{IMAGES_4K}</code>"))
        self.lbl_glm4k_manifest = QLabel("manifest: …")
        self.lbl_glm4k_manifest.setWordWrap(True)
        layout.addWidget(self.lbl_glm4k_manifest)
        row_lim = QHBoxLayout()
        row_lim.addWidget(QLabel("Лимит кадров (0 = все):"))
        from PySide6.QtWidgets import QSpinBox

        self.spin_glm4k_max = QSpinBox()
        self.spin_glm4k_max.setRange(0, 200_000)
        self.spin_glm4k_max.setValue(0)
        self.spin_glm4k_max.setToolTip("Для теста укажите 20–100; 0 — все ~15k+ фото (долго, API)")
        row_lim.addWidget(self.spin_glm4k_max)
        layout.addLayout(row_lim)
        b1 = QPushButton("① GLM: разметить 4K (resume)")
        b1.clicked.connect(self.on_glm4k_label)
        layout.addWidget(b1)
        b2 = QPushButton("② Собрать datasets/car_rust_hitl из GLM-меток")
        b2.clicked.connect(self.on_glm4k_sync)
        layout.addWidget(b2)
        b3 = QPushButton("③ Обучить YOLO (runs/glm_4k_train)")
        b3.clicked.connect(self.on_glm4k_train)
        layout.addWidget(b3)
        b4 = QPushButton("④ Сверка YOLO vs GLM + превью")
        b4.clicked.connect(self.on_glm4k_compare)
        layout.addWidget(b4)
        b5 = QPushButton("⑤ График обучения (PNG)")
        b5.clicked.connect(self.on_glm4k_plot)
        layout.addWidget(b5)
        row_open = QHBoxLayout()
        for label, path in (
            ("manifest", GLM_4K_LABEL_RUN),
            ("compare", COMPARE_PREVIEW_DIR),
            ("train", RUN_DIR_GLM_4K),
            ("report", GLM_YOLO_COMPARE_DIR),
        ):
            btn = QPushButton(f"Открыть {label}")
            btn.clicked.connect(lambda _=False, p=path: self._open_path(p))
            row_open.addWidget(btn)
        layout.addLayout(row_open)
        self.log_glm4k = QTextEdit()
        self.log_glm4k.setReadOnly(True)
        layout.addWidget(self.log_glm4k, stretch=1)
        self._refresh_glm4k_manifest()
        return w

    def _refresh_glm4k_manifest(self):
        if not hasattr(self, "lbl_glm4k_manifest"):
            return
        try:
            from glm_4k_train_pipeline import manifest_stats

            st = manifest_stats()
            self.lbl_glm4k_manifest.setText(
                f"GLM готово: <b>{st.get('labeled_ok', 0)}</b> | "
                f"manifest: {st.get('manifest', '')} | stats: {st.get('stats')}"
            )
        except Exception as exc:
            self.lbl_glm4k_manifest.setText(str(exc))

    def _glm4k_log(self, msg: str):
        if hasattr(self, "log_glm4k"):
            self.log_glm4k.append(msg)

    def on_glm4k_label(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Занято", "Дождитесь завершения фоновой задачи")
            return
        lim = self.spin_glm4k_max.value()
        n = len(list_image_paths(IMAGES_4K))
        cap = lim if lim > 0 else n
        if QMessageBox.question(
            self,
            "GLM 4K",
            f"Разметить до <b>{cap}</b> фото GLM? (resume пропускает готовые)\n"
            f"Это может занять часы и много запросов API.",
        ) != QMessageBox.StandardButton.Yes:
            return
        self.worker = GlmLabel4kWorker(max_images=lim, redo=False)
        self.worker.log.connect(self._glm4k_log)
        self.worker.finished_ok.connect(self._on_glm4k_label_done)
        self.worker.failed.connect(lambda e: QMessageBox.critical(self, "GLM", e))
        self.worker.start()

    def _on_glm4k_label_done(self, stats: dict):
        self._glm4k_log(str(stats))
        self._refresh_glm4k_manifest()

    def on_glm4k_sync(self):
        from glm_4k_train_pipeline import sync_hitl_dataset_from_4k_glm

        try:
            r = sync_hitl_dataset_from_4k_glm(log=self._glm4k_log)
            if r.get("ok"):
                QMessageBox.information(self, "Датасет", str(r))
                self._refresh_counts()
            else:
                QMessageBox.warning(self, "Датасет", r.get("error", "?"))
        except Exception as exc:
            QMessageBox.critical(self, "Датасет", str(exc))

    def on_glm4k_train(self):
        if self.worker and self.worker.isRunning():
            return
        from glm_4k_train_pipeline import base_train_params_glm_4k, glm_4k_best_weights, glm_4k_last_weights

        weights = glm_4k_best_weights()
        if not os.path.isfile(weights):
            weights = glm_4k_last_weights() if os.path.isfile(glm_4k_last_weights()) else DEFAULT_YOLO
        dev = self.device if self.train_on_gpu else "cpu"
        self.worker = TrainEpochWorker(
            weights,
            dev,
            TRAIN_MAX_EPOCHS,
            train_params_fn=base_train_params_glm_4k,
            weights_best_fn=glm_4k_best_weights,
            weights_last_fn=glm_4k_last_weights,
        )
        self.worker.log.connect(self._glm4k_log)
        self.worker.epoch_progress.connect(
            lambda ep, m50, m_all, peak, det: self._glm4k_log(det)
        )
        self.worker.finished_ok.connect(self._on_glm4k_train_done)
        self.worker.failed.connect(lambda e: QMessageBox.critical(self, "Train", e))
        self.worker.start()

    def _on_glm4k_train_done(self, weights_path: str):
        self._glm4k_log(f"Веса: {weights_path}")
        from glm_4k_train_pipeline import plot_training_curves

        plot_training_curves()

    def on_glm4k_compare(self):
        if self.worker and self.worker.isRunning():
            return
        from glm_4k_train_pipeline import glm_4k_best_weights

        w = glm_4k_best_weights()
        if not os.path.isfile(w):
            QMessageBox.warning(self, "Сверка", "Сначала обучите YOLO (③)")
            return
        lim = self.spin_glm4k_max.value()
        self.worker = GlmCompare4kWorker(w, max_images=lim)
        self.worker.log.connect(self._glm4k_log)
        self.worker.finished_ok.connect(
            lambda r: QMessageBox.information(self, "Сверка", str(r))
        )
        self.worker.failed.connect(lambda e: QMessageBox.critical(self, "Сверка", e))
        self.worker.start()

    def on_glm4k_plot(self):
        from glm_4k_train_pipeline import plot_training_curves

        r = plot_training_curves()
        if r.get("ok"):
            QMessageBox.information(self, "График", f"Сохранено:\n{r.get('png')}")
            if r.get("png") and os.path.isfile(r["png"]):
                os.startfile(r["png"])  # type: ignore[attr-defined]
        else:
            QMessageBox.warning(self, "График", r.get("error", "?"))

    def _page_setup(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel("<h2>Подготовка датасета</h2>"))
        layout.addWidget(self.gpu_label)
        btn_probe = QPushButton("Проверить GPU (пробный прогон YOLO)")
        btn_probe.clicked.connect(self.on_probe_gpu)
        layout.addWidget(btn_probe)
        self.lbl_counts = QLabel("Метки manual: …")
        layout.addWidget(self.lbl_counts)
        btn_sync = QPushButton("Собрать datasets/car_rust_hitl из images_sorted + manual")
        btn_sync.clicked.connect(self.on_sync)
        layout.addWidget(btn_sync)
        btn_reset = QPushButton(
            f"Полный сброс: удалить старые .pt + обучение с {YOLO_MODEL_LABEL} с нуля"
        )
        btn_reset.clicked.connect(self.on_reset_hitl_weights)
        layout.addWidget(btn_reset)
        val_hint = (
            "<b>все</b> размеченные кадры → val (и train для обучения); 4K — после закрытия цикла."
            if HITL_VAL_ALL
            else f"<b>{HITL_VAL_TARGET}</b> фото в val (стратификация)."
        )
        layout.addWidget(QLabel(f"<i>Сборка датасета: {val_hint}</i>"))
        self.lbl_state = QLabel(self._state_text())
        layout.addWidget(self.lbl_state)
        btn_go = QPushButton("Перейти к обучению →")
        btn_go.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        layout.addWidget(btn_go)
        layout.addStretch()
        self._refresh_counts()
        return w

    def _page_train(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel(
            f"<h2>Шаг 2: обучение до резкого падения mAP (макс. {TRAIN_MAX_EPOCHS} эпох)</h2>"
            f"<p>Модель: {YOLO_MODEL_LABEL} ({DEFAULT_YOLO}). Эпохи крутятся, пока val mAP50 и mAP "
            f"не упадут заметно от пика — затем сверка и цикл заново.</p>"
        ))
        self.lbl_train_device = QLabel()
        layout.addWidget(self.lbl_train_device)
        self.lbl_epoch = QLabel()
        layout.addWidget(self.lbl_epoch)
        row = QHBoxLayout()
        self.btn_train = QPushButton("▶ Обучать до падения mAP → сверка")
        self.btn_train.clicked.connect(self.on_train_epoch)
        row.addWidget(self.btn_train)
        self.btn_stop_train = QPushButton("■ Остановить обучение")
        self.btn_stop_train.setEnabled(False)
        self.btn_stop_train.setToolTip(
            "Мягкая остановка после текущей эпохи (сохранятся best.pt / last.pt)"
        )
        self.btn_stop_train.clicked.connect(self.on_stop_train)
        row.addWidget(self.btn_stop_train)
        layout.addLayout(row)
        self.lbl_train_live = QLabel("Метрики val: —")
        self.lbl_train_live.setWordWrap(True)
        self.lbl_train_live.setStyleSheet(
            "QLabel { background: #2d2d30; padding: 8px; border-radius: 4px; font-size: 13px; }"
        )
        layout.addWidget(self.lbl_train_live)
        self.progress = QProgressBar()
        self.progress.setRange(0, TRAIN_MAX_EPOCHS)
        self.progress.setValue(0)
        self.progress.setFormat("Эпоха %v / %m")
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        metrics_split = QSplitter(Qt.Orientation.Horizontal)
        self.table_train_epochs = QTableWidget(0, 5)
        self.table_train_epochs.setHorizontalHeaderLabels(
            ["Эп", "mAP50", "mAP", "пик mAP50", "P / R"]
        )
        self.table_train_epochs.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table_train_epochs.setMaximumHeight(240)
        self.table_train_epochs.setAlternatingRowColors(True)
        metrics_split.addWidget(self.table_train_epochs)
        self.log_train = QTextEdit()
        self.log_train.setReadOnly(True)
        self.log_train.setFont(QFont("Consolas", 10))
        self.log_train.setPlaceholderText(
            "Здесь появятся эпохи и mAP после запуска обучения (без консоли PyCharm)."
        )
        metrics_split.addWidget(self.log_train)
        metrics_split.setStretchFactor(0, 2)
        metrics_split.setStretchFactor(1, 3)
        layout.addWidget(metrics_split, stretch=1)
        self.lbl_metrics = QLabel("Итог фазы: —")
        layout.addWidget(self.lbl_metrics)
        close_row = QHBoxLayout()
        btn_close_train = QPushButton("Завершить цикл обучения (разблокировать 4K)")
        btn_close_train.clicked.connect(self.on_close_training)
        close_row.addWidget(btn_close_train)
        btn_review = QPushButton("К сверке вручную →")
        btn_review.clicked.connect(self.on_prepare_review)
        close_row.addWidget(btn_review)
        layout.addLayout(close_row)
        self._update_epoch_label()
        self._update_device_labels()
        return w

    def _device_status_html(self, message: str) -> str:
        mode = "GPU" if self.train_on_gpu else "CPU"
        return f"<b>Устройство:</b> {mode} — {message}"

    def _update_device_labels(self):
        self.gpu_label.setText(self._device_status_html(self.device_message))
        if hasattr(self, "lbl_train_device"):
            self.lbl_train_device.setText(
                f"Обучение пойдёт на: <b>{device_label(self.device)}</b>"
                + (" ✓" if self.train_on_gpu else " (медленный режим)")
            )
        self._update_infer_state()

    def _page_review(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Val-фото</b>"))
        self.list_review = QListWidget()
        self.list_review.currentRowChanged.connect(self.on_review_select)
        left.addWidget(self.list_review, stretch=1)
        btn_refresh = QPushButton("Сохранить превью на диск (опционально)")
        btn_refresh.clicked.connect(self.on_run_val_predict)
        left.addWidget(btn_refresh)
        layout.addLayout(left, stretch=1)
        right = QVBoxLayout()
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Порог conf для превью:"))
        self.slider_pred_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_pred_conf.setRange(5, 350)
        self.slider_pred_conf.setValue(int(HITL_INFER_CONF * 1000))
        self.slider_pred_conf.valueChanged.connect(self._on_pred_conf_changed)
        conf_row.addWidget(self.slider_pred_conf, stretch=1)
        self.lbl_pred_conf = QLabel("")
        conf_row.addWidget(self.lbl_pred_conf)
        right.addLayout(conf_row)
        role_row = QHBoxLayout()
        self.btn_brush_miss = QPushButton("Кисть: пропуск (красный)")
        self.btn_brush_miss.setCheckable(True)
        self.btn_brush_miss.setChecked(True)
        self.btn_brush_miss.clicked.connect(lambda: self._set_brush_role("miss"))
        role_row.addWidget(self.btn_brush_miss)
        self.btn_brush_approve = QPushButton("Кисть: модель верна (жёлтый)")
        self.btn_brush_approve.setCheckable(True)
        self.btn_brush_approve.clicked.connect(lambda: self._set_brush_role("approve"))
        role_row.addWidget(self.btn_brush_approve)
        right.addLayout(role_row)
        right.addWidget(QLabel(
            "<i>Золотой бокс — подтверждённый pred (клик по голубому). "
            "Жёлтая кисть / золотые боксы попадают в датасет при сохранении пачкой.</i>"
        ))
        self.review_info = QLabel("—")
        right.addWidget(self.review_info)
        self.canvas_review = ReviewCanvas()
        right.addWidget(self.canvas_review, stretch=1)
        btns = QHBoxLayout()
        approve = QPushButton("✓ Одобрить фазу → снова обучение")
        approve.clicked.connect(self.on_approve_epoch)
        btns.addWidget(approve)
        fix = QPushButton("Править пропуски (кисть) →")
        fix.clicked.connect(lambda: self.stack.setCurrentIndex(3))
        btns.addWidget(fix)
        right.addLayout(btns)
        layout.addLayout(right, stretch=3)
        return w

    def _page_brush(self) -> QWidget:
        w = QWidget()
        layout = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Фото для правок</b>"))
        self.list_brush = QListWidget()
        self.list_brush.currentRowChanged.connect(self.on_brush_select)
        left.addWidget(self.list_brush, stretch=1)
        layout.addLayout(left, 1)
        right = QVBoxLayout()
        tools = QGroupBox("Кисть: пропуск (красный) / модель верна (жёлтый)")
        form = QFormLayout(tools)
        self.chk_brush = QPushButton("Режим кисти: ВЫКЛ")
        self.chk_brush.setCheckable(True)
        self.chk_brush.toggled.connect(self.on_brush_toggle)
        form.addRow(self.chk_brush)
        self.btn_brush_miss_b = QPushButton("Режим: пропуск")
        self.btn_brush_miss_b.setCheckable(True)
        self.btn_brush_miss_b.setChecked(True)
        self.btn_brush_miss_b.clicked.connect(lambda: self._set_brush_role("miss"))
        self.btn_brush_approve_b = QPushButton("Режим: модель верна")
        self.btn_brush_approve_b.setCheckable(True)
        self.btn_brush_approve_b.clicked.connect(lambda: self._set_brush_role("approve"))
        form.addRow(self.btn_brush_miss_b, self.btn_brush_approve_b)
        self.slider_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush.setRange(6, 80)
        self.slider_brush.setValue(18)
        self.slider_brush.valueChanged.connect(self.on_brush_size)
        form.addRow("Размер", self.slider_brush)
        clear = QPushButton("Очистить кисть на фото")
        clear.clicked.connect(self.on_clear_brush_overlay)
        form.addRow(clear)
        right.addWidget(tools)
        self.canvas_brush = ReviewCanvas()
        right.addWidget(self.canvas_brush, stretch=1)
        row = QHBoxLayout()
        self.lbl_pending_masks = QLabel("Несохранённых правок: 0")
        right.addWidget(self.lbl_pending_masks)
        save = QPushButton("Сохранить все правки пачкой + влить в метки")
        save.clicked.connect(self.on_save_reinforcement)
        row.addWidget(save)
        nxt = QPushButton("Сохранить пачкой и снова обучение →")
        nxt.clicked.connect(self.on_after_corrections)
        row.addWidget(nxt)
        right.addLayout(row)
        layout.addLayout(right, 3)
        note = QLabel(
            "<i>Листайте фото и отмечайте кистью — правки копятся в памяти. "
            f"При смене кадра текущая маска не теряется. "
            "«Сохранить пачкой» записывает все отмеченные фото разом.</i>"
        )
        layout.addWidget(note)
        return w

    def _page_infer(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel("<h2>Прогон images_4k$</h2>"))
        layout.addWidget(QLabel(
            "Результаты: <code>runs/hitl_4k_infer/pred/</code> — кадры с боксами; "
            "<code>pred/labels/</code> — метки YOLO (.txt); "
            "<code>runs/hitl_4k_infer/summary.txt</code> — сводка."
        ))
        layout.addWidget(QLabel(
            "Доступно только после «Завершить цикл обучения» и двойного подтверждения."
        ))
        self.lbl_infer_state = QLabel()
        layout.addWidget(self.lbl_infer_state)
        self.lbl_infer_summary = QLabel()
        self.lbl_infer_summary.setWordWrap(True)
        layout.addWidget(self.lbl_infer_summary)
        row_infer = QHBoxLayout()
        open_pred = QPushButton("Открыть папку pred в проводнике")
        open_pred.clicked.connect(lambda: self._open_path(HITL_4K_PRED_DIR))
        row_infer.addWidget(open_pred)
        refresh_sum = QPushButton("Обновить сводку")
        refresh_sum.clicked.connect(self._refresh_4k_summary)
        row_infer.addWidget(refresh_sum)
        layout.addLayout(row_infer)
        self.btn_infer = QPushButton("Запустить прогон 4K…")
        self.btn_infer.clicked.connect(self.on_infer_4k)
        self.btn_infer.setEnabled(False)
        layout.addWidget(self.btn_infer)
        self.log_infer = QTextEdit()
        self.log_infer.setReadOnly(True)
        layout.addWidget(self.log_infer, stretch=1)
        self._update_infer_state()
        self._refresh_4k_summary()
        return w

    def _open_path(self, path: str):
        if not os.path.isdir(path):
            QMessageBox.information(self, "Папка", f"Каталога пока нет:\n{path}")
            return
        try:
            os.startfile(path)  # type: ignore[attr-defined]
        except AttributeError:
            subprocess.run(["xdg-open", path], check=False)

    def _refresh_4k_summary(self):
        if not hasattr(self, "lbl_infer_summary"):
            return
        stats = summarize_4k_infer()
        if stats.get("ok"):
            self.lbl_infer_summary.setText(
                "<b>Последний прогон:</b><br>"
                + format_4k_infer_summary(stats).replace("\n", "<br>")
            )
        else:
            self.lbl_infer_summary.setText(
                f"<i>Прогона ещё не было или папка пуста ({HITL_4K_PRED_DIR}).</i>"
            )

    def _goto_page(self, index: int):
        self.stack.setCurrentIndex(index)

    def _on_page_changed(self, index: int):
        if index in (2, 3):
            self._stash_current_overlay()
        if index == 3:
            row = self.list_brush.currentRow()
            if row < 0:
                row = self.list_review.currentRow()
            if row >= 0:
                stem, split, path = self.review_items[row]
                self._load_stem_into_canvases(stem, split, path)
            if self.chk_brush.isChecked():
                self.canvas_brush.set_brush_mode(True)
                self.canvas_brush.set_brush_size(self.slider_brush.value())

    def _state_text(self) -> str:
        w = self.state.weights_path or resolve_weights(self.state)
        return (
            f"Эпоха: {self.state.epoch} | одобрено: {self.state.total_approved} | "
            f"обучение закрыто: {self.state.training_closed} | веса: {os.path.basename(w)}"
        )

    def _refresh_counts(self):
        manual_n = len(list_manual_stems())
        hitl_n = len(list_labeled_stems())
        self.lbl_counts.setText(
            f"manual: <b>{manual_n}</b> | HITL (train+val): <b>{hitl_n}</b> "
            f"(нажмите «Собрать…» после правок)"
        )
        self.lbl_state.setText(self._state_text())

    def _update_epoch_label(self):
        self.lbl_epoch.setText(
            f"Всего эпох за все фазы: <b>{self.state.epoch}</b> | "
            f"одобрено фаз: {self.state.total_approved} | "
            f"цикл: обучение до падения mAP (макс. {TRAIN_MAX_EPOCHS}) → сверка → правки"
        )

    def _append_train_log(self, msg: str) -> None:
        if not hasattr(self, "log_train"):
            return
        self.log_train.append(msg)
        bar = self.log_train.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _reset_train_phase_ui(self) -> None:
        self.table_train_epochs.setRowCount(0)
        self.progress.setRange(0, TRAIN_MAX_EPOCHS)
        self.progress.setValue(0)
        self.lbl_train_live.setText(
            f"<b>Фаза обучения</b> — ждём первую эпоху (макс. {TRAIN_MAX_EPOCHS})…"
        )

    def _on_train_epoch_progress(
        self, ep: int, m50: float, m_all: float, peak50: float, detail: str,
    ) -> None:
        device = getattr(self.worker, "actual_device", "…")
        self.progress.setValue(min(ep, TRAIN_MAX_EPOCHS))
        self.lbl_train_live.setText(
            f"<b>Фаза:</b> эп. {ep}/{TRAIN_MAX_EPOCHS} на {device} | "
            f"mAP50=<b>{m50:.4f}</b> (пик <b>{peak50:.4f}</b>) | mAP={m_all:.4f}"
        )
        self.lbl_metrics.setText(
            f"Текущая: mAP50={m50:.4f}, mAP={m_all:.4f} | пик mAP50={peak50:.4f} (эп. {ep})"
        )
        snap = parse_results_last_row()
        pr = snap.get("metrics/precision(B)")
        rc = snap.get("metrics/recall(B)")
        pr_r = (
            f"{pr:.3f} / {rc:.3f}"
            if pr is not None and rc is not None
            else "—"
        )
        row = self.table_train_epochs.rowCount()
        self.table_train_epochs.insertRow(row)
        for col, text in enumerate(
            [str(ep), f"{m50:.4f}", f"{m_all:.4f}", f"{peak50:.4f}", pr_r]
        ):
            self.table_train_epochs.setItem(row, col, QTableWidgetItem(text))
        self.table_train_epochs.scrollToBottom()
        self._append_train_log(detail)

    def _update_pending_label(self):
        n = len(self._overlay_dirty)
        if hasattr(self, "lbl_pending_masks"):
            self.lbl_pending_masks.setText(
                f"Несохранённых правок: <b>{n}</b>"
                + (" — нажмите «Сохранить пачкой»" if n else "")
            )

    def _set_brush_role(self, role: str):
        self._set_brush_role_ui(role)
        self.canvas_review.set_brush_role(role)
        self.canvas_brush.set_brush_role(role)

    def _set_brush_role_ui(self, role: str):
        miss = role == "miss"
        if hasattr(self, "btn_brush_miss"):
            self.btn_brush_miss.setChecked(miss)
            self.btn_brush_approve.setChecked(not miss)
        if hasattr(self, "btn_brush_miss_b"):
            self.btn_brush_miss_b.setChecked(miss)
            self.btn_brush_approve_b.setChecked(not miss)

    def _list_stem_label(self, stem: str) -> str:
        prefix = "● " if stem in self._overlay_dirty else ""
        return f"{prefix}{stem}"

    def _refresh_review_list_labels(self):
        for i, (stem, _split, _path) in enumerate(self.review_items):
            text = self._list_stem_label(stem)
            if self.list_review.item(i):
                self.list_review.item(i).setText(text)
            if self.list_brush.item(i):
                self.list_brush.item(i).setText(text)

    def _sync_canvases_from_brush(self) -> None:
        self.canvas_review._overlay = self.canvas_brush._overlay.copy()
        self.canvas_review._overlay_approve = self.canvas_brush._overlay_approve.copy()
        self.canvas_review._approved_pred_boxes = list(self.canvas_brush._approved_pred_boxes)

    def _sync_canvases_from_review(self) -> None:
        self.canvas_brush._overlay = self.canvas_review._overlay.copy()
        self.canvas_brush._overlay_approve = self.canvas_review._overlay_approve.copy()
        self.canvas_brush._approved_pred_boxes = list(self.canvas_review._approved_pred_boxes)

    def _stash_current_overlay(self) -> None:
        if not self._edit_stem:
            return
        if self.stack.currentIndex() == 3:
            self._sync_canvases_from_brush()
        else:
            self._sync_canvases_from_review()
        canvas = self.canvas_review
        stem = self._edit_stem
        self._overlay_pending[stem] = canvas._overlay.copy()
        self._approve_overlay_pending[stem] = canvas._overlay_approve.copy()
        self._approved_boxes_pending[stem] = list(canvas._approved_pred_boxes)
        has_edit = (
            ReviewCanvas.overlay_has_paint(canvas._overlay)
            or ReviewCanvas.overlay_has_paint(canvas._overlay_approve)
            or bool(canvas._approved_pred_boxes)
        )
        if has_edit:
            self._overlay_dirty.add(stem)
        else:
            self._overlay_dirty.discard(stem)
        self._update_pending_label()
        self._refresh_review_list_labels()

    def _overlay_for_stem(self, stem: str, mask_path: str) -> QImage | None:
        if stem in self._overlay_pending:
            return self._overlay_pending[stem].copy()
        if os.path.isfile(mask_path):
            loaded = QImage(mask_path)
            if not loaded.isNull():
                return loaded.convertToFormat(QImage.Format.Format_ARGB32)
        return None

    def _approve_overlay_for_stem(self, stem: str, mask_path: str) -> QImage | None:
        if stem in self._approve_overlay_pending:
            return self._approve_overlay_pending[stem].copy()
        if os.path.isfile(mask_path):
            loaded = QImage(mask_path)
            if not loaded.isNull():
                return loaded.convertToFormat(QImage.Format.Format_ARGB32)
        return None

    def _approved_boxes_for_stem(self, stem: str, img_w: int, img_h: int) -> list[YoloBox]:
        if stem in self._approved_boxes_pending:
            return list(self._approved_boxes_pending[stem])
        path = os.path.join(APPROVED_PRED_BOXES, f"{stem}.txt")
        return load_boxes(path, img_w, img_h)

    def on_toggle_approved_pred(self, pred_index: int) -> None:
        if not self._edit_stem or pred_index < 0:
            return
        canvas = self._active_canvas()
        if pred_index >= len(canvas._pred_boxes):
            return
        box = canvas._pred_boxes[pred_index]
        key = rect_to_yolo_line(box.rect, canvas._img_w, canvas._img_h)
        approved = list(canvas._approved_pred_boxes)
        removed = False
        for i, ab in enumerate(approved):
            if rect_to_yolo_line(ab.rect, canvas._img_w, canvas._img_h) == key:
                approved.pop(i)
                removed = True
                break
        if not removed:
            approved.append(YoloBox(box.class_id, QRectF(box.rect)))
        canvas._approved_pred_boxes = approved
        other = self.canvas_brush if canvas is self.canvas_review else self.canvas_review
        other._approved_pred_boxes = list(approved)
        self._overlay_dirty.add(self._edit_stem)
        self._update_pending_label()
        self._refresh_review_list_labels()
        canvas.update()
        other.update()
        row = self.list_review.currentRow()
        if row >= 0:
            stem, split, path = self.review_items[row]
            self._refresh_review_info(stem, split, path, len(canvas._pred_boxes))

    def on_overlay_edited(self):
        if self._edit_stem:
            self._stash_current_overlay()

    def _load_stem_into_canvases(self, stem: str, split: str, path: str) -> None:
        pix = QPixmap(path)
        if pix.isNull():
            return
        lbl = os.path.join(HITL_ROOT, "labels", split, f"{stem}.txt")
        iw, ih = pix.width(), pix.height()
        gt = dedupe_loaded_boxes(load_boxes(lbl, iw, ih), iw, ih)
        pred, max_conf = self._live_pred_boxes(path, pix.width(), pix.height())
        self._pred_conf_max = max_conf
        conf = self.slider_pred_conf.value() / 1000.0 if hasattr(self, "slider_pred_conf") else HITL_INFER_CONF
        mask = os.path.join(REINFORCE_MASKS, f"{stem}.png")
        amask = os.path.join(APPROVED_MASKS, f"{stem}.png")
        overlay = self._overlay_for_stem(stem, mask)
        aoverlay = self._approve_overlay_for_stem(stem, amask)
        approved_pred = self._approved_boxes_for_stem(stem, pix.width(), pix.height())
        self.canvas_review.load_scene(
            pix, gt, pred, mask, overlay, amask, aoverlay, approved_pred,
        )
        self.canvas_brush.load_scene(
            pix, gt, pred, mask, overlay, amask, aoverlay, approved_pred,
        )
        self._edit_stem = stem
        self._refresh_review_info(stem, split, path, len(pred), max_conf)

    def _refresh_review_info(
        self, stem: str, split: str, path: str, pred_n: int, max_conf: float = 0.0,
    ) -> None:
        conf = self.slider_pred_conf.value() / 1000.0 if hasattr(self, "slider_pred_conf") else HITL_INFER_CONF
        wname = os.path.basename(self._yolo_weights_path or resolve_weights(self.state, prefer_best=True))
        n_ok = len(self.canvas_review._approved_pred_boxes)
        hint = ""
        if pred_n == 0:
            hint = f" | <span style='color:#f88'>нет pred при conf≥{conf:.3f} (max {max_conf:.3f})</span>"
        self.review_info.setText(
            f"{stem} | GT | pred {pred_n} | подтв. {n_ok} | conf≥{conf:.3f} | {wname} | "
            f"<span style='color:#5f5'>зелёный=GT</span>, "
            f"<span style='color:#5cf'>голубой=pred</span>, "
            f"<span style='color:#fd5'>золотой=верно</span>, "
            f"красный=пропуск, жёлтый=верно (кисть)"
            + hint
            + (" | <b>несохранённые правки</b>" if stem in self._overlay_dirty else "")
        )

    def _update_infer_state(self):
        if hasattr(self, "lbl_infer_state"):
            if self.state.training_closed:
                self.lbl_infer_state.setText(
                    f"Обучение закрыто — прогон на {device_label(self.device)} (двойное подтверждение)."
                )
                self.btn_infer.setEnabled(True)
            else:
                self.lbl_infer_state.setText("Сначала завершите цикл обучения на шаге 2.")
                self.btn_infer.setEnabled(False)

    def on_probe_gpu(self):
        self.gpu_label.setText("<i>Проверка GPU (пробная эпоха YOLO)…</i>")
        self.worker = GpuProbeWorker()
        self.worker.done.connect(self._on_probe_done)
        self.worker.start()

    def _on_probe_done(self, device, message: str, on_gpu: bool):
        self.device = device
        self.device_message = message
        self.train_on_gpu = on_gpu
        self._update_device_labels()
        if hasattr(self, "log_train"):
            self.log_train.append(f"Проверка устройства: {message}")

    def on_sync(self):
        try:
            stats = sync_hitl_dataset()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка", str(exc))
            return
        QMessageBox.information(
            self, "Датасет",
            f"manual: {stats['manual']} → HITL: {stats['total']} фото\n"
            f"train {stats['train']}, val {stats['val']}"
            + (" (все кадры)" if stats.get("val_all") else f" (цель {HITL_VAL_TARGET})")
            + f", боксов {stats['boxes']}\n"
            f"масок подкрепления: {stats['masks_merged']}, "
            f"подтв. модели: {stats.get('approved_masks_merged', 0)} масок, "
            f"{stats.get('approved_boxes_merged', 0)} файлов боксов | "
            f"не прочитано: {stats.get('masks_unreadable', 0)}, без фото: {stats['skipped_no_image']}\n"
            f"класс: body_rust | data: datasets/car_rust_hitl/data.yaml",
        )
        self._refresh_counts()

    def on_train_epoch(self):
        try:
            sync_hitl_dataset()
        except Exception as exc:
            QMessageBox.critical(self, "Датасет", str(exc))
            return
        if not os.path.isfile(DATA_YAML):
            QMessageBox.warning(self, "Датасет", "Сначала соберите датасет на шаге 1.")
            return
        weights = resolve_weights(self.state, prefer_best=True)
        self._reset_train_phase_ui()
        self._append_train_log(f"База весов: {weights}")

        self.btn_train.setEnabled(False)
        self.btn_stop_train.setEnabled(True)
        self.progress.setVisible(True)
        if not self.train_on_gpu:
            answer = QMessageBox.question(
                self, "CPU fallback",
                "GPU не прошёл быструю проверку — запустить эпоху на CPU?\n"
                "(внутри воркера будет реальная проверка GPU, возможен fallback)",
            )
            if answer != QMessageBox.StandardButton.Yes:
                self.btn_train.setEnabled(True)
                self.btn_stop_train.setEnabled(False)
                self.progress.setVisible(False)
                return

        self._append_train_log(
            f"—— Фаза (до падения mAP, макс. {TRAIN_MAX_EPOCHS} эп.) | "
            f"{device_label(self.device)} ——"
        )
        self._append_train_log(
            "Лог эпох и mAP — в таблице и тексте ниже. Консоль PyCharm не нужна."
        )

        self.worker = TrainEpochWorker(weights, device=self.device, max_epochs=TRAIN_MAX_EPOCHS)
        self.worker.log.connect(self._append_train_log)
        self.worker.epoch_progress.connect(self._on_train_epoch_progress)
        self.worker.finished_ok.connect(self._on_train_done)
        self.worker.failed.connect(self._on_train_fail)
        self.worker.start()

    def on_stop_train(self):
        w = self.worker
        if not isinstance(w, TrainEpochWorker) or not w.isRunning():
            self.btn_stop_train.setEnabled(False)
            return
        w.request_stop("остановлено пользователем (кнопка)")
        self.btn_stop_train.setEnabled(False)
        self._append_train_log(
            "Запрошена остановка — дождитесь конца текущей эпохи (best/last сохранятся)…"
        )
        self.statusBar().showMessage("Остановка обучения после текущей эпохи…", 8000)

    def _on_train_done(self, last_pt: str):
        self.progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.btn_stop_train.setEnabled(False)
        n = int(getattr(self.worker, "epochs_completed", 0) or 0)
        if n > 0:
            self.state.epoch += n
        best_pt = best_weights_path()
        self.state.weights_path = best_pt if os.path.isfile(best_pt) else last_pt
        self._invalidate_yolo_cache()
        exported = publish_hitl_weights()
        best_m = parse_best_metrics()
        last_m = parse_latest_metrics()
        metrics = {**last_m, **best_m}
        if metrics:
            metrics["device"] = getattr(
                self.worker, "actual_device", device_label(self.device)
            )
        self.state.last_metrics = metrics
        self.state.save()
        val_n = len([
            f for f in os.listdir(os.path.join(HITL_ROOT, "images", "val"))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]) if os.path.isdir(os.path.join(HITL_ROOT, "images", "val")) else 0
        best_map = metrics.get("metrics/mAP50(B)", 0)
        best_ep = int(metrics.get("best_epoch", 0))
        last_map = last_m.get("metrics/mAP50(B)", 0)
        last_m_all = last_m.get(METRIC_MAP, 0)
        self.lbl_metrics.setText(
            f"Итог фазы: best mAP50={best_map:.4f} (эп.{best_ep}), last mAP50={last_map:.4f}, "
            f"last mAP={last_m_all:.4f}"
        )
        self._update_epoch_label()
        stop_reason = getattr(self.worker, "stop_reason", "")
        self._append_train_log(
            f"Фаза: {n} эпох на {getattr(self.worker, 'actual_device', '?')}. "
            f"Причина остановки: {stop_reason or '—'}. "
            f"best mAP50={best_map:.4f} (эп.{best_ep}), last={last_map:.4f}. "
            f"{metrics_flap_explanation(val_n)}"
        )
        export_msg = f"\nЭкспорт: {exported}" if exported else ""
        QMessageBox.information(
            self, "Пора на сверку",
            f"В этой фазе: {n} эпох (всего за всё время: {self.state.epoch}).\n"
            f"Остановка: {stop_reason or 'завершено'}.\n"
            f"best mAP50={best_map:.4f} (эпоха {best_ep}), last mAP50={last_map:.4f}.{export_msg}\n"
            f"В боте: DAMAGE_MODEL_PATH=car_rust_hitl.pt, "
            f"DAMAGE_CONFIDENCE={HITL_INFER_CONF}, DAMAGE_MIN_CONF={HITL_INFER_MIN_CONF}\n"
            "На сверке двигайте ползунок conf, пока не появятся голубые боксы.",
        )
        self.stack.setCurrentIndex(2)
        self.on_prepare_review()

    def _on_train_fail(self, msg: str):
        self.progress.setVisible(False)
        self.btn_train.setEnabled(True)
        self.btn_stop_train.setEnabled(False)
        QMessageBox.critical(self, "Обучение", msg)

    def on_close_training(self):
        if self.state.epoch < 1:
            QMessageBox.warning(self, "Рано", "Сначала выполните хотя бы одну эпоху.")
            return
        answer = QMessageBox.question(
            self, "Закрыть обучение",
            "Зафиксировать веса и разрешить прогон images_4k$?\n"
            "Дальнейшие эпохи всё ещё можно запускать вручную.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.state.training_closed = True
        self.state.save()
        self._update_infer_state()
        self.stack.setCurrentIndex(4)
        QMessageBox.information(self, "Готово", "Прогон 4K разблокирован (нужно ещё подтверждение).")

    def on_prepare_review(self):
        val_dir = os.path.join(HITL_ROOT, "images", "val")
        if not os.path.isdir(val_dir):
            return
        self.review_items.clear()
        for name in sorted(os.listdir(val_dir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(name)[0]
            self.review_items.append((stem, "val", os.path.join(val_dir, name)))
        self.list_review.clear()
        self.list_brush.clear()
        for stem, _split, _path in self.review_items:
            self.list_review.addItem(self._list_stem_label(stem))
            self.list_brush.addItem(self._list_stem_label(stem))
        if self.review_items:
            self.list_review.setCurrentRow(0)

    def on_reset_hitl_weights(self):
        w = QMessageBox.warning(
            self, "Полный сброс",
            "Удалить старые .pt, runs/hitl_train и обнулить счётчик эпох?\n"
            f"Следующее обучение — с {DEFAULT_YOLO} с нуля.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if w != QMessageBox.StandardButton.Yes:
            return
        removed = purge_legacy_models()
        self._overlay_pending.clear()
        self._approve_overlay_pending.clear()
        self._approved_boxes_pending.clear()
        self._overlay_dirty.clear()
        self.state.epoch = 0
        self.state.weights_path = ""
        self.state.last_metrics = {}
        self.state.save()
        self._update_epoch_label()
        self._update_pending_label()
        self._refresh_counts()
        msg = "\n".join(removed[:8]) if removed else "(ничего не найдено)"
        QMessageBox.information(
            self, "Сброс",
            f"Готово. Удалено/очищено:\n{msg}\n\nСоберите датасет и запустите обучение.",
        )

    def on_run_val_predict(self):
        weights = resolve_weights(self.state, prefer_best=True)
        val_dir = os.path.join(HITL_ROOT, "images", "val")
        self.worker = PredictWorker(weights, val_dir, PRED_CACHE, self.device)
        self.worker.log.connect(lambda s: self.statusBar().showMessage(s, 5000))
        self.worker.finished_ok.connect(lambda: QMessageBox.information(self, "OK", "Превью предсказаний обновлено"))
        self.worker.failed.connect(lambda m: QMessageBox.warning(self, "Predict", m))
        self.worker.start()

    def _pred_boxes_for_stem(self, stem: str) -> list[YoloBox]:
        pred_label = os.path.join(PRED_CACHE, "pred", "labels", f"{stem}.txt")
        img_path = None
        for _s, _sp, p in self.review_items:
            if _s == stem:
                img_path = p
                break
        if not img_path:
            return []
        pix = QPixmap(img_path)
        return load_boxes(pred_label, pix.width(), pix.height())

    def on_review_select(self, row: int):
        if row < 0 or row >= len(self.review_items):
            return
        self._stash_current_overlay()
        stem, split, path = self.review_items[row]
        self._load_stem_into_canvases(stem, split, path)
        if self.list_brush.currentRow() != row:
            self.list_brush.blockSignals(True)
            self.list_brush.setCurrentRow(row)
            self.list_brush.blockSignals(False)

    def on_brush_select(self, row: int):
        if row < 0 or row >= len(self.review_items):
            return
        self._stash_current_overlay()
        stem, split, path = self.review_items[row]
        self._load_stem_into_canvases(stem, split, path)
        if self.list_review.currentRow() != row:
            self.list_review.blockSignals(True)
            self.list_review.setCurrentRow(row)
            self.list_review.blockSignals(False)

    def on_brush_toggle(self, on: bool):
        self.chk_brush.setText(f"Режим кисти: {'ВКЛ' if on else 'ВЫКЛ'}")
        self.canvas_review.set_brush_mode(on)
        self.canvas_brush.set_brush_mode(on)

    def on_brush_size(self, value: int):
        self.canvas_review.set_brush_size(value)
        self.canvas_brush.set_brush_size(value)

    def on_clear_brush_overlay(self):
        role = self.canvas_brush._brush_role
        if role == "approve":
            self.canvas_review.clear_approve_overlay()
            self.canvas_brush.clear_approve_overlay()
        else:
            self.canvas_review.clear_overlay()
            self.canvas_brush.clear_overlay()
        if self._edit_stem:
            self._stash_current_overlay()
            self.canvas_review.update()
            self.canvas_brush.update()

    def _active_canvas(self) -> ReviewCanvas:
        return self.canvas_brush if self.stack.currentIndex() == 3 else self.canvas_review

    def _stem_image_size(self, stem: str) -> tuple[int, int, str]:
        for s, _split, path in self.review_items:
            if s == stem:
                pix = QPixmap(path)
                return pix.width(), pix.height(), path
        return 0, 0, ""

    def on_save_reinforcement(self) -> bool:
        self._stash_current_overlay()
        stems = sorted(self._overlay_dirty)
        if not stems:
            QMessageBox.information(
                self, "Нечего сохранять",
                "Нет несохранённых правок.\n"
                "Красная/жёлтая кисть или золотые боксы — затем «Сохранить пачкой».",
            )
            return False
        os.makedirs(REINFORCE_MASKS, exist_ok=True)
        os.makedirs(APPROVED_MASKS, exist_ok=True)
        os.makedirs(APPROVED_PRED_BOXES, exist_ok=True)
        saved_miss: list[str] = []
        saved_approve: list[str] = []
        saved_boxes: list[str] = []
        for stem in stems:
            overlay = self._overlay_pending.get(stem)
            aoverlay = self._approve_overlay_pending.get(stem)
            boxes = self._approved_boxes_pending.get(stem, [])
            miss_paint = overlay is not None and ReviewCanvas.overlay_has_paint(overlay)
            appr_paint = aoverlay is not None and ReviewCanvas.overlay_has_paint(aoverlay)
            if not (miss_paint or appr_paint or boxes):
                self._overlay_dirty.discard(stem)
                continue
            if miss_paint and overlay is not None:
                overlay.save(os.path.join(REINFORCE_MASKS, f"{stem}.png"))
                saved_miss.append(stem)
            if appr_paint and aoverlay is not None:
                aoverlay.save(os.path.join(APPROVED_MASKS, f"{stem}.png"))
                saved_approve.append(stem)
            if boxes:
                w, h, _ = self._stem_image_size(stem)
                if w > 0:
                    lines = boxes_to_label_lines(boxes, w, h)
                    with open(
                        os.path.join(APPROVED_PRED_BOXES, f"{stem}.txt"),
                        "w",
                        encoding="utf-8",
                    ) as handle:
                        handle.write("\n".join(lines) + ("\n" if lines else ""))
                    saved_boxes.append(stem)
        if not (saved_miss or saved_approve or saved_boxes):
            return False
        try:
            sync_hitl_dataset()
        except Exception as exc:
            QMessageBox.critical(self, "Синхронизация", str(exc))
            return False
        for stem in stems:
            self._overlay_dirty.discard(stem)
        self._update_pending_label()
        self._refresh_review_list_labels()
        QMessageBox.information(
            self, "Сохранено",
            f"пропуски: {len(saved_miss)}, подтв. маски: {len(saved_approve)}, "
            f"подтв. боксы: {len(saved_boxes)}\n"
            f"Примеры: {', '.join((saved_miss or saved_approve or saved_boxes)[:10])}\n"
            "Боксы влиты в datasets/car_rust_hitl.",
        )
        return True

    def on_after_corrections(self):
        if self._overlay_dirty:
            if not self.on_save_reinforcement():
                return
        else:
            answer = QMessageBox.question(
                self, "Без правок",
                "Несохранённых правок нет. Снова запустить обучение до падения mAP?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.stack.setCurrentIndex(1)

    def on_approve_epoch(self):
        if self._overlay_dirty:
            answer = QMessageBox.question(
                self, "Несохранённые правки",
                f"Есть {len(self._overlay_dirty)} несохранённых масок.\n"
                "Сохранить пачкой перед одобрением блока?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            if answer == QMessageBox.StandardButton.Yes and not self.on_save_reinforcement():
                return
        self.state.total_approved += 1
        self.state.save()
        QMessageBox.information(
            self, "Одобрено",
            f"Фаза до эпохи {self.state.epoch} одобрена.\n"
            "Запустите обучение до падения mAP или внесите правки кистью.",
        )
        self.stack.setCurrentIndex(1)

    def _on_infer_4k_done(self):
        self._refresh_4k_summary()
        stats = summarize_4k_infer()
        QMessageBox.information(
            self,
            "Прогон 4K завершён",
            format_4k_infer_summary(stats)
            + "\n\nОткройте pred/ в проводнике (кнопка на этой странице).",
        )

    def on_infer_4k(self):
        if not self.state.training_closed:
            QMessageBox.warning(self, "Запрещено", "Сначала завершите цикл обучения.")
            return
        if not os.path.isdir(IMAGES_4K):
            QMessageBox.warning(self, "Папка", f"Нет каталога: {IMAGES_4K}")
            return
        n_files = len(list_image_paths(IMAGES_4K))
        w1 = QMessageBox.question(
            self, "Подтверждение 1/2",
            f"Запустить прогон обученной модели на <b>{n_files}</b> фото из images_4k$?\n"
            "Это долгая операция на GPU.",
        )
        if w1 != QMessageBox.StandardButton.Yes:
            return
        w2 = QMessageBox.warning(
            self, "Подтверждение 2/2",
            "Вы уверены? Прогон начнётся только после этой кнопки «Yes».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if w2 != QMessageBox.StandardButton.Yes:
            return
        if not self.train_on_gpu:
            answer = QMessageBox.question(
                self, "CPU",
                "Прогон 4K на CPU может занять очень долго. Продолжить?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        out = os.path.join(BASE_DIR, "runs", "hitl_4k_infer")
        self.btn_infer.setEnabled(False)
        self.worker = PredictWorker(resolve_weights(self.state), IMAGES_4K, out, self.device)
        self.worker.log.connect(self.log_infer.append)
        self.worker.finished_ok.connect(self._on_infer_4k_done)
        self.worker.failed.connect(lambda m: QMessageBox.critical(self, "Ошибка", m))
        self.worker.finished.connect(lambda: self.btn_infer.setEnabled(True))
        self.worker.start()


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())