# -*- coding: utf-8 -*-
"""
Ядро HITL-студии: пути, датасет, маски→YOLO, состояние, GPU/CPU-обучение.

Источник разметки: images_sorted + datasets/car_rust/labels/manual (класс body_rust).
Сборка HITL: datasets/car_rust_hitl (train/val, фиксированный seed).
Не путать с datasets/car_rust — псевдо-разметка из build_car_rust_dataset.py.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import dataclass, field

# ============================================================
# Пути
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGES_SORTED = os.path.join(BASE_DIR, "images_sorted")
IMAGES_4K = os.path.join(BASE_DIR, "images_4k$")
MANUAL_LABELS = os.path.join(BASE_DIR, "datasets", "car_rust", "labels", "manual")
HITL_ROOT = os.path.join(BASE_DIR, "datasets", "car_rust_hitl")
REINFORCE_MASKS = os.path.join(HITL_ROOT, "reinforcement_masks")
APPROVED_MASKS = os.path.join(HITL_ROOT, "approved_model_masks")
APPROVED_PRED_BOXES = os.path.join(HITL_ROOT, "approved_pred_boxes")
# Негативы (пустые метки). inbox — старые/спорные, clean — собранные чистым правилом
# (scripts/mine_hard_negatives.py), rejected — отбракованные при аудите.
NEGATIVES_INBOX = os.path.join(HITL_ROOT, "negatives_inbox")
NEGATIVES_CLEAN = os.path.join(HITL_ROOT, "negatives_clean")
NEGATIVES_REJECTED = os.path.join(HITL_ROOT, "negatives_rejected")
HITL_NEGATIVES_INBOX = NEGATIVES_INBOX  # обратная совместимость
DATA_YAML = os.path.join(HITL_ROOT, "data.yaml")

# Если задан — кадры из этой папки добавляются в train с пустыми метками (hard negatives).
# По умолчанию выключено, чтобы состав датасета не менялся неявно.
# Пример: set HITL_NEGATIVES_TRAIN_DIR=datasets/car_rust_hitl/negatives_clean
NEGATIVES_TRAIN_DIR = os.environ.get("HITL_NEGATIVES_TRAIN_DIR", "").strip()

RUN_DIR = os.path.join(BASE_DIR, "runs", "hitl_train")
RUN_NAME = "hitl_epoch"
STATE_PATH = os.path.join(BASE_DIR, "runs", "hitl_state.json")

LOCAL_WEIGHTS = os.path.join(BASE_DIR, "car_rust_local.pt")
HITL_EXPORT = os.path.join(BASE_DIR, "car_rust_hitl.pt")
# YOLO26 (Ultralytics 8.4+): s — ~10M параметров, нормально для RTX 3050 6 ГБ
DEFAULT_YOLO = "yolo26s.pt"
YOLO_MODEL_LABEL = "YOLO26s"
# Пороги для слабой дообученной модели (mAP на val часто 0.1–0.2)
HITL_INFER_CONF = 0.08
HITL_INFER_MIN_CONF = 0.12

HITL_SEED = 42
# ВНИМАНИЕ: при True все размеченные кадры дублируются в train и val, поэтому val mAP
# отражает запоминание, а не качество (замер 09.12.2026: val == train по содержимому).
# Для честных метрик используйте datasets/car_rust_groupsplit (сплит по машинам):
#   python scripts/build_group_split.py && python scripts/honest_eval.py --epochs 80
HITL_VAL_ALL = True
HITL_VAL_TARGET = 50  # используется только если HITL_VAL_ALL=False
HITL_VAL_RATIO = 0.20
# Обучение: эпохи подряд до резкого падения val mAP / mAP50 (см. should_stop_on_map_sharp_drop)
TRAIN_MAX_EPOCHS = 400
TRAIN_MIN_EPOCHS = 12
METRIC_MAP50 = "metrics/mAP50(B)"
METRIC_MAP = "metrics/mAP50-95(B)"
# Падение от пика в текущем прогоне (переобучение)
MAP_SHARP_DROP_FROM_PEAK50 = 0.04
MAP_SHARP_DROP_FROM_PEAK = 0.03
MAP_PEAK_MIN_EPOCHS_AFTER = 2
# Резкий шаг вниз за одну эпоху (оба показателя)
MAP_SHARP_STEP50 = 0.028
MAP_SHARP_STEP = 0.022
CLASS_ID = 0
CLASS_NAME = "body_rust"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
MIN_MASK_BOX_AREA = 0.003
MAX_MASK_BOXES_PER_IMAGE = 10
LABEL_NMS_IOU = 0.52
MASK_MORPH_CLOSE = 21

HALLUC_PREC_MAX = 0.22
HALLUC_REC_MIN = 0.33
FINETUNE_LR0 = 0.00035
# fine-tune с best.pt: пик на 1-й эпохе часто ложный — пороги мягче
FINETUNE_DROP50 = 0.07
FINETUNE_DROP_MAP = 0.05
FINETUNE_EPOCHS_AFTER_PEAK = 10
MIN_PEAK_EPOCH_INDEX = 3  # пик не в первых 3 эпохах фазы (индекс 0..2)
# Fine-tune: mAP50 у потолка, mAP почти не растёт — не крутить сотни эпох впустую
FINETUNE_PLATEAU_EPOCHS = 22
FINETUNE_PLATEAU_M50_EPS = 0.0045
FINETUNE_PLATEAU_MAP_WINDOW = 18
FINETUNE_PLATEAU_MAP_GAIN = 0.010

os.makedirs(RUN_DIR, exist_ok=True)
os.makedirs(REINFORCE_MASKS, exist_ok=True)
os.makedirs(APPROVED_MASKS, exist_ok=True)
os.makedirs(APPROVED_PRED_BOXES, exist_ok=True)

# Старая папка масок (до переноса в reinforcement_masks)
_LEGACY_MASKS = os.path.join(BASE_DIR, "datasets", "hitl_reinforce_masks")


def last_weights_path() -> str:
    return os.path.join(RUN_DIR, RUN_NAME, "weights", "last.pt")


def best_weights_path() -> str:
    return os.path.join(RUN_DIR, RUN_NAME, "weights", "best.pt")


def hitl_run_subdir() -> str:
    return os.path.join(RUN_DIR, RUN_NAME)


def reset_hitl_training_dir() -> None:
    """Удаляет каталог текущего прогона (hitl_epoch)."""
    sub = hitl_run_subdir()
    if os.path.isdir(sub):
        shutil.rmtree(sub, ignore_errors=True)


def purge_legacy_models() -> list[str]:
    """
    Удаляет дообученные/старые веса. Оставляет только базовый yolo26s.pt для старта с нуля.
    """
    removed: list[str] = []
    files = [
        LOCAL_WEIGHTS,
        HITL_EXPORT,
        os.path.join(BASE_DIR, "rust_model.pt"),
        os.path.join(BASE_DIR, "yolov8n.pt"),
        os.path.join(BASE_DIR, "yolov8s.pt"),
    ]
    for path in files:
        if os.path.isfile(path):
            try:
                os.remove(path)
                removed.append(path)
            except OSError:
                pass
    for sub in (
        RUN_DIR,
        os.path.join(BASE_DIR, "runs", "detect", "car_rust_hitl"),
        os.path.join(BASE_DIR, "runs", "detect", "car_rust_run"),
        os.path.join(BASE_DIR, "runs", "hitl_4k_infer"),
        os.path.join(RUN_DIR, "hitl_gpu_probe"),
    ):
        if os.path.isdir(sub):
            shutil.rmtree(sub, ignore_errors=True)
            removed.append(sub + "/")
    reset_hitl_training_dir()
    return removed


# ============================================================
# Состояние HITL
# ============================================================
@dataclass
class HitlState:
    epoch: int = 0
    total_approved: int = 0
    training_closed: bool = False
    weights_path: str = ""
    last_metrics: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "HitlState":
        if os.path.isfile(STATE_PATH):
            try:
                with open(STATE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
            except Exception:
                return cls()
        return cls()

    def save(self) -> None:
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, ensure_ascii=False, indent=2)


# ============================================================
# Устройство
# ============================================================
def device_label(device) -> str:
    if isinstance(device, int) and device >= 0:
        return f"cuda:{device}"
    if isinstance(device, str):
        return device
    return "cpu"


def gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


GPU_EXTRA = dict(device=0, amp=True, workers=2)
CPU_EXTRA = dict(device="cpu", amp=False, workers=0)

# Малый датасет: умеренные аугментации + фиксированный seed/disk cache (без cache=ram)
HITL_TRAIN_EXTRA = dict(
    single_cls=True,
    mosaic=0.35,
    mixup=0.01,
    copy_paste=0.02,
    fliplr=0.5,
    degrees=8.0,
    translate=0.08,
    scale=0.35,
    close_mosaic=15,
    cache="disk",
    deterministic=True,
    seed=HITL_SEED,
)


def base_train_params(epochs: int = 1) -> dict:
    return dict(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=960,
        batch=3,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.05,
        warmup_epochs=5.0,
        cos_lr=True,
        patience=TRAIN_MAX_EPOCHS,
        project=RUN_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
        **HITL_TRAIN_EXTRA,
    )


def hitl_finetune_overrides(weights_path: str) -> dict:
    """Продолжение с best.pt — меньше lr и аугментаций, чтобы не «разъезжалась» модель."""
    if not weights_path or not os.path.isfile(weights_path):
        return {}
    name = os.path.basename(weights_path).lower()
    if name in ("yolo26s.pt", "yolo26n.pt", "yolov8n.pt") and not os.path.isfile(
        best_weights_path()
    ):
        return {}
    return dict(
        lr0=FINETUNE_LR0,
        lrf=0.02,
        warmup_epochs=0.0,
        mosaic=0.2,
        mixup=0.0,
        copy_paste=0.0,
        degrees=4.0,
    )


def train_imgsz() -> int:
    return int(base_train_params(1)["imgsz"])


def try_gpu_epoch(sample_limit: int = 16) -> bool:
    """CUDA + короткий predict (без лишнего train на доле датасета)."""
    del sample_limit
    if not os.path.isfile(DATA_YAML):
        return False
    try:
        import torch
        from ultralytics import YOLO

        if not torch.cuda.is_available():
            return False
        torch.zeros(1, device="cuda").item()

        state = HitlState.load()
        model = YOLO(resolve_weights(state))
        val_dir = os.path.join(HITL_ROOT, "images", "val")
        sample = None
        if os.path.isdir(val_dir):
            for name in sorted(os.listdir(val_dir)):
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    sample = os.path.join(val_dir, name)
                    break
        if sample:
            model.predict(
                source=sample,
                device=0,
                imgsz=train_imgsz(),
                conf=0.01,
                verbose=False,
            )
        return True
    except Exception as exc:
        print(f"[GPU probe] failed: {str(exc)[:300]}")
        return False


def probe_train_device(quick: bool = True) -> tuple[object, str, bool]:
    if not gpu_available():
        return "cpu", "CUDA недоступна — обучение на CPU", False
    if quick:
        return 0, "CUDA доступна (быстрая проверка)", True
    ok = try_gpu_epoch(sample_limit=8)
    if ok:
        return 0, "GPU прошёл пробную эпоху ✓", True
    return "cpu", "GPU-проба упала — fallback на CPU", False


# ============================================================
# Веса и метрики
# ============================================================
def resolve_weights(state: HitlState, prefer_best: bool = True) -> str:
    """По умолчанию best.pt — last после переобучения хуже и даёт галлюцинации."""
    best = best_weights_path()
    last = last_weights_path()
    order = (best, last) if prefer_best else (last, best)
    for path in order:
        if os.path.isfile(path):
            return path
    if state.weights_path and os.path.isfile(state.weights_path):
        return state.weights_path
    if os.path.isfile(HITL_EXPORT):
        return HITL_EXPORT
    # car_rust_local.pt — старый yolov8n, архитектура несовместима с YOLO26
    return DEFAULT_YOLO


def publish_hitl_weights() -> str | None:
    """Копирует best.pt → car_rust_hitl.pt для бота (.env DAMAGE_MODEL_PATH)."""
    src = best_weights_path() if os.path.isfile(best_weights_path()) else last_weights_path()
    if not os.path.isfile(src):
        return None
    shutil.copy2(src, HITL_EXPORT)
    return HITL_EXPORT


def _read_results_df():
    results = os.path.join(RUN_DIR, RUN_NAME, "results.csv")
    if not os.path.isfile(results):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(results)
        if df.empty:
            return None
        df.columns = [c.strip() for c in df.columns]
        return df
    except Exception:
        return None


def parse_latest_metrics() -> dict:
    df = _read_results_df()
    if df is None:
        return {}
    last = df.iloc[-1].to_dict()
    return {k.strip(): v for k, v in last.items() if isinstance(v, (int, float))}


def parse_results_last_row() -> dict:
    """Последняя строка results.csv (эпоха, mAP, лоссы) — для логов в студии."""
    df = _read_results_df()
    if df is None:
        return {}
    row = df.iloc[-1]
    out: dict = {}
    if "epoch" in row.index:
        try:
            out["epoch"] = int(row["epoch"])
        except (TypeError, ValueError):
            out["epoch"] = len(df)
    else:
        out["epoch"] = len(df)
    for key in (
        METRIC_MAP50,
        METRIC_MAP,
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
    ):
        if key in row.index:
            val = row[key]
            if isinstance(val, (int, float)) and val == val:
                out[key.strip()] = float(val)
    return out


def parse_best_metrics() -> dict:
    """Строка с максимальным mAP50 (best.pt в Ultralytics выбирается так же)."""
    df = _read_results_df()
    if df is None:
        return {}
    col = "metrics/mAP50(B)"
    if col not in df.columns:
        return parse_latest_metrics()
    row = df.loc[df[col].idxmax()]
    out = {k.strip(): v for k, v in row.to_dict().items() if isinstance(v, (int, float))}
    out["best_epoch"] = int(row.get("epoch", 0))
    out["metrics/mAP50(B)"] = float(row[col])
    last_col = "metrics/mAP50-95(B)"
    if last_col in row.index:
        out[last_col] = float(row[last_col])
    return out


def metrics_flap_explanation(val_count: int) -> str:
    note = (
        f"Val = все {val_count} размеченных кадров (метрики на полном наборе)."
        if HITL_VAL_ALL
        else f"На val {val_count} фото."
    )
    return (
        f"{note} Сверка при падении mAP или лимите {TRAIN_MAX_EPOCHS} эпох. "
        "Финальная проверка — images_4k$ после закрытия обучения."
    )


def should_stop_on_map_sharp_drop(
    map50_series: list[float],
    map_series: list[float],
    prec_series: list[float] | None = None,
    rec_series: list[float] | None = None,
    finetune: bool = False,
) -> tuple[bool, str]:
    """
    True — пора на сверку: переобучение, резкий спад или низкий P при высоком R (галлюцинации).
    """
    n = len(map50_series)
    if n < TRAIN_MIN_EPOCHS or len(map_series) != n:
        return False, ""

    peak50 = max(map50_series)
    peak_map = max(map_series)
    i_peak50 = map50_series.index(peak50)
    i_peak_map = map_series.index(peak_map)
    cur50 = map50_series[-1]
    cur_map = map_series[-1]
    epochs_since_peak50 = n - 1 - i_peak50
    epochs_since_peak = n - 1 - min(i_peak50, i_peak_map)

    drop50_thr = FINETUNE_DROP50 if finetune else MAP_SHARP_DROP_FROM_PEAK50
    drop_map_thr = FINETUNE_DROP_MAP if finetune else MAP_SHARP_DROP_FROM_PEAK
    after_peak = FINETUNE_EPOCHS_AFTER_PEAK if finetune else MAP_PEAK_MIN_EPOCHS_AFTER
    after_peak50 = FINETUNE_EPOCHS_AFTER_PEAK if finetune else 4
    min_peak_i = MIN_PEAK_EPOCH_INDEX

    drop50 = peak50 - cur50
    drop_map = peak_map - cur_map
    if (
        i_peak50 >= min_peak_i
        and epochs_since_peak >= after_peak
        and drop50 >= drop50_thr
        and drop_map >= drop_map_thr
    ):
        return (
            True,
            f"падение от пика: mAP50 {peak50:.4f}→{cur50:.4f}, "
            f"mAP {peak_map:.4f}→{cur_map:.4f}",
        )

    if (
        i_peak50 >= min_peak_i
        and epochs_since_peak50 >= after_peak50
        and drop50 >= drop50_thr
    ):
        return (
            True,
            f"mAP50 от пика: {peak50:.4f}→{cur50:.4f} (эпох с пика: {epochs_since_peak50})",
        )

    if prec_series and rec_series and len(prec_series) == n and len(rec_series) == n:
        p, r = prec_series[-1], rec_series[-1]
        if p <= HALLUC_PREC_MAX and r >= HALLUC_REC_MIN:
            return True, f"галлюцинации val: precision={p:.3f}, recall={r:.3f}"

    if n >= 2:
        prev50 = map50_series[-2]
        prev_map = map_series[-2]
        step50 = prev50 - cur50
        step_map = prev_map - cur_map
        if (
            step50 >= MAP_SHARP_STEP50
            and step_map >= MAP_SHARP_STEP
            and cur50 <= peak50 - 0.008
        ):
            return (
                True,
                f"резкий спад за эпоху: mAP50 {prev50:.4f}→{cur50:.4f}, "
                f"mAP {prev_map:.4f}→{cur_map:.4f}",
            )

    if finetune and n >= TRAIN_MIN_EPOCHS:
        if (
            epochs_since_peak50 >= FINETUNE_PLATEAU_EPOCHS
            and (peak50 - cur50) <= FINETUNE_PLATEAU_M50_EPS
            and n >= FINETUNE_PLATEAU_MAP_WINDOW
        ):
            map_ago = map_series[-FINETUNE_PLATEAU_MAP_WINDOW]
            if cur_map - map_ago < FINETUNE_PLATEAU_MAP_GAIN:
                return (
                    True,
                    f"fine-tune плато: mAP50≈пик ({peak50:.4f}) уже {epochs_since_peak50} эп., "
                    f"прирост mAP за {FINETUNE_PLATEAU_MAP_WINDOW} эп. "
                    f"{map_ago:.4f}→{cur_map:.4f}",
                )

    return False, ""


# ============================================================
# Датасет
# ============================================================
def _count_hitl_images() -> int:
    n = 0
    for split in ("train", "val"):
        img_dir = os.path.join(HITL_ROOT, "images", split)
        if os.path.isdir(img_dir):
            n += sum(
                1 for name in os.listdir(img_dir)
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS
            )
    return n


def _stem_box_count(stem: str) -> int:
    return len(_read_manual_lines(stem))


def _stratified_val_stems(stems: list[str], val_n: int, seed: int) -> set[str]:
    """
    Val: равномерно по числу боксов (не случайный кусок — иначе метрики прыгают).
    """
    if val_n >= len(stems):
        return set(stems)
    ranked = sorted([(_stem_box_count(s), s) for s in stems], key=lambda x: (x[0], x[1]))
    val: set[str] = set()
    step = len(ranked) / val_n
    for i in range(val_n):
        idx = min(len(ranked) - 1, int((i + 0.5) * step))
        val.add(ranked[idx][1])
    rng = random.Random(seed)
    while len(val) < val_n:
        val.add(rng.choice(stems))
    while len(val) > val_n:
        val.remove(rng.choice(tuple(val)))
    return val


def _find_source_image(stem: str) -> str | None:
    if not os.path.isdir(IMAGES_SORTED):
        return None
    for name in os.listdir(IMAGES_SORTED):
        s, ext = os.path.splitext(name)
        if s == stem and ext.lower() in IMAGE_EXTS:
            return os.path.join(IMAGES_SORTED, name)
    return None


def _read_manual_lines(stem: str) -> list[str]:
    path = os.path.join(MANUAL_LABELS, f"{stem}.txt")
    if not os.path.isfile(path):
        return []
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) != 5:
                continue
            lines.append(f"{CLASS_ID} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
    return lines


def _mask_paths_for_stem(stem: str) -> list[str]:
    paths = [
        os.path.join(REINFORCE_MASKS, f"{stem}.png"),
        os.path.join(_LEGACY_MASKS, f"{stem}.png"),
    ]
    return [p for p in paths if os.path.isfile(p)]


def _approved_mask_paths_for_stem(stem: str) -> list[str]:
    p = os.path.join(APPROVED_MASKS, f"{stem}.png")
    return [p] if os.path.isfile(p) else []


def _read_approved_pred_lines(stem: str) -> list[str]:
    path = os.path.join(APPROVED_PRED_BOXES, f"{stem}.txt")
    if not os.path.isfile(path):
        return []
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) == 5:
                lines.append(f"{CLASS_ID} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
    return lines


IMAGE_FILE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff", ".heic", ".heif")


HITL_4K_INFER_DIR = os.path.join(BASE_DIR, "runs", "hitl_4k_infer")
HITL_4K_PRED_DIR = os.path.join(HITL_4K_INFER_DIR, "pred")


def summarize_4k_infer(pred_dir: str | None = None) -> dict:
    """Сводка по YOLO txt после прогона 4K: runs/hitl_4k_infer/pred."""
    pred = pred_dir or HITL_4K_PRED_DIR
    labels = os.path.join(pred, "labels")
    if not os.path.isdir(pred):
        return {"ok": False, "error": f"нет каталога {pred}"}
    jpgs = [
        f for f in os.listdir(pred)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]
    txt_files = []
    if os.path.isdir(labels):
        txt_files = [f for f in os.listdir(labels) if f.lower().endswith(".txt")]
    photos_with_boxes = 0
    total_boxes = 0
    if os.path.isdir(labels):
        for name in txt_files:
            path = os.path.join(labels, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    lines = [ln.strip() for ln in fh if ln.strip()]
            except OSError:
                continue
            if lines:
                photos_with_boxes += 1
                total_boxes += len(lines)
    return {
        "ok": True,
        "pred_dir": os.path.abspath(pred),
        "labels_dir": os.path.abspath(labels) if os.path.isdir(labels) else "",
        "images": len(jpgs),
        "label_files": len(txt_files),
        "photos_with_boxes": photos_with_boxes,
        "total_boxes": total_boxes,
    }


def format_4k_infer_summary(stats: dict) -> str:
    if not stats.get("ok"):
        return stats.get("error") or "нет данных"
    return (
        f"Картинки с боксами: {stats['photos_with_boxes']} / {stats['images']}\n"
        f"Всего боксов (по .txt): {stats['total_boxes']}\n"
        f"Папка кадров: {stats['pred_dir']}\n"
        f"Метки YOLO: {stats['labels_dir']}"
    )


def list_image_paths(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        return []
    out: list[str] = []
    for name in sorted(os.listdir(directory)):
        low = name.lower()
        if any(low.endswith(sfx) for sfx in IMAGE_FILE_SUFFIXES):
            full = os.path.join(directory, name)
            if os.path.isfile(full):
                out.append(full)
    return out


def _pil_bytes_to_bgr(data: bytes):
    """Декод через Pillow (AVIF/HEIC и .jpg с неверным содержимым)."""
    try:
        import cv2
        import numpy as np
        from io import BytesIO
        from PIL import Image, ImageOps

        pil = ImageOps.exif_transpose(Image.open(BytesIO(data)))
        rgb = np.asarray(pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def read_image_bgr(path: str):
    """BGR для OpenCV/YOLO: imdecode + Pillow (кириллица, AVIF под видом .jpg)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    im = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if im is not None:
        return im
    head = data[:16].tobytes() if data.size >= 16 else b""
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return _pil_bytes_to_bgr(data.tobytes())
    return _pil_bytes_to_bgr(data.tobytes())


def _read_mask_rgba(mask_path: str):
    """Чтение маски (PIL — пути с кириллицей на Windows; fallback cv2.imdecode)."""
    try:
        import numpy as np
        from PIL import Image

        rgba = np.array(Image.open(mask_path).convert("RGBA"))
        return rgba
    except Exception:
        pass
    try:
        import cv2
        import numpy as np

        data = np.fromfile(mask_path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if bgr is None:
            return None
        if bgr.ndim == 2:
            return np.dstack([bgr, bgr, bgr, np.full_like(bgr, 255)])
        if bgr.shape[2] == 4:
            return cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGBA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    except Exception:
        return None


def _mask_to_yolo_lines(mask_path: str, img_w: int, img_h: int) -> list[str]:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []

    rgba = _read_mask_rgba(mask_path)
    if rgba is None:
        return []
    r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]
    yellow = ((r > 160) & (g > 120) & (b < 140)).astype(np.uint8) * 255
    red = (((r > 40) & (r > g + 10)) | ((r > 40) & (r > b + 10))).astype(np.uint8) * 255
    mask = np.where(yellow > 0, yellow, np.where(a > 8, a.astype(np.uint8), red))
    if mask.max() == 0:
        mask = red

    k = max(3, MASK_MORPH_CLOSE | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects: list[tuple[float, str]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = (bw * bh) / max(1, img_w * img_h)
        if area < MIN_MASK_BOX_AREA:
            continue
        cx = (x + bw / 2) / img_w
        cy = (y + bh / 2) / img_h
        nw = bw / img_w
        nh = bh / img_h
        rects.append((area, f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"))
    rects.sort(key=lambda t: t[0], reverse=True)
    lines = [ln for _a, ln in rects[:MAX_MASK_BOXES_PER_IMAGE]]
    return dedupe_yolo_lines(lines, img_w, img_h, LABEL_NMS_IOU)


def _yolo_line_rect(line: str, img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        cx, cy, nw, nh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    except ValueError:
        return None
    x1 = (cx - nw / 2) * img_w
    y1 = (cy - nh / 2) * img_h
    return x1, y1, nw * img_w, nh * img_h


def _rect_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-9)


def dedupe_yolo_lines(
    lines: list[str],
    img_w: int,
    img_h: int,
    iou_thr: float = LABEL_NMS_IOU,
) -> list[str]:
    """NMS по IoU — убирает кашу из дублирующихся боксов в разметке."""
    items: list[tuple[float, str, tuple[float, float, float, float]]] = []
    for ln in lines:
        r = _yolo_line_rect(ln, img_w, img_h)
        if r is None:
            continue
        items.append((r[2] * r[3], ln, r))
    items.sort(key=lambda t: t[0], reverse=True)
    kept: list[str] = []
    kept_r: list[tuple[float, float, float, float]] = []
    for _area, ln, r in items:
        if any(_rect_iou(r, kr) >= iou_thr for kr in kept_r):
            continue
        kept.append(ln)
        kept_r.append(r)
    return kept


def _merge_label_lines(manual: list[str], extra: list[str]) -> list[str]:
    if not extra:
        return manual
    seen = {ln.strip() for ln in manual}
    out = list(manual)
    for ln in extra:
        if ln.strip() not in seen:
            out.append(ln.strip())
            seen.add(ln.strip())
    return out


def _write_data_yaml() -> None:
    hitl_posix = HITL_ROOT.replace("\\", "/")
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write(
            f"path: {hitl_posix}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"nc: 1\n"
            f"names:\n  {CLASS_ID}: {CLASS_NAME}\n"
        )


def list_manual_stems() -> list[str]:
    if not os.path.isdir(MANUAL_LABELS):
        return []
    stems = []
    for name in os.listdir(MANUAL_LABELS):
        if name.endswith(".txt"):
            stems.append(os.path.splitext(name)[0])
    return sorted(stems)


def list_labeled_stems() -> list[str]:
    """Стемы с парой image+label в car_rust_hitl (после sync)."""
    stems = []
    for split in ("train", "val"):
        img_dir = os.path.join(HITL_ROOT, "images", split)
        lbl_dir = os.path.join(HITL_ROOT, "labels", split)
        if not os.path.isdir(img_dir):
            continue
        for name in os.listdir(img_dir):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS:
                continue
            if os.path.isfile(os.path.join(lbl_dir, f"{stem}.txt")):
                stems.append(stem)
    return stems


def merged_label_lines(stem: str) -> list[str]:
    for split in ("train", "val"):
        path = os.path.join(HITL_ROOT, "labels", split, f"{stem}.txt")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return [ln.strip() for ln in f if ln.strip()]
    return []


def sync_hitl_dataset() -> dict:
    """
    Собирает datasets/car_rust_hitl из images_sorted + manual + reinforcement_masks.
    """
    stats = {
        "manual": 0,
        "total": 0,
        "train": 0,
        "val": 0,
        "boxes": 0,
        "skipped_no_image": 0,
        "masks_merged": 0,
        "approved_masks_merged": 0,
        "approved_boxes_merged": 0,
        "masks_unreadable": 0,
        "val_target": HITL_VAL_TARGET,
        "val_all": HITL_VAL_ALL,
    }

    if not os.path.isdir(MANUAL_LABELS):
        raise FileNotFoundError(f"Нет папки ручной разметки: {MANUAL_LABELS}")
    if not os.path.isdir(IMAGES_SORTED):
        raise FileNotFoundError(f"Нет папки фото: {IMAGES_SORTED}")

    stems = list_manual_stems()
    stats["manual"] = len(stems)

    paired: list[str] = []
    for stem in stems:
        if _find_source_image(stem):
            paired.append(stem)
        else:
            stats["skipped_no_image"] += 1

    if not paired:
        raise RuntimeError("Нет пар фото+manual для сборки HITL")

    if HITL_VAL_ALL:
        val_set = set(paired)
    else:
        val_n = min(HITL_VAL_TARGET, len(paired) - 10)
        val_n = max(1, val_n)
        val_set = set(_stratified_val_stems(paired, val_n, HITL_SEED))

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = os.path.join(HITL_ROOT, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    from PIL import Image

    for stem in paired:
        src = _find_source_image(stem)
        assert src is not None
        if HITL_VAL_ALL:
            splits = ("train", "val")
        else:
            splits = ("val",) if stem in val_set else ("train",)

        w, h = Image.open(src).size
        manual = _read_manual_lines(stem)
        mask_lines: list[str] = []
        for mpath in _mask_paths_for_stem(stem):
            lines = _mask_to_yolo_lines(mpath, w, h)
            if lines:
                mask_lines.extend(lines)
            elif os.path.getsize(mpath) > 64:
                stats["masks_unreadable"] += 1
        if mask_lines:
            stats["masks_merged"] += 1
        approve_lines: list[str] = list(_read_approved_pred_lines(stem))
        if approve_lines:
            stats["approved_boxes_merged"] += 1
        for mpath in _approved_mask_paths_for_stem(stem):
            al = _mask_to_yolo_lines(mpath, w, h)
            if al:
                stats["approved_masks_merged"] += 1
            approve_lines.extend(al)
        extra = _merge_label_lines(mask_lines, approve_lines)
        label_lines = dedupe_yolo_lines(_merge_label_lines(manual, extra), w, h, LABEL_NMS_IOU)
        label_text = "\n".join(label_lines) + ("\n" if label_lines else "")

        for split in splits:
            dst_img = os.path.join(HITL_ROOT, "images", split, f"{stem}.jpg")
            if split == splits[0]:
                Image.open(src).convert("RGB").save(dst_img, quality=92)
            else:
                shutil.copy2(
                    os.path.join(HITL_ROOT, "images", splits[0], f"{stem}.jpg"),
                    dst_img,
                )
            lbl_path = os.path.join(HITL_ROOT, "labels", split, f"{stem}.txt")
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write(label_text)
        stats["boxes"] += len(label_lines)

    if HITL_VAL_ALL:
        stats["train"] = len(paired)
        stats["val"] = len(paired)
    else:
        stats["train"] = len(paired) - len(val_set)
        stats["val"] = len(val_set)
    stats["total"] = len(paired)

    # Hard negatives: пустые метки, только train (в val их быть не должно).
    stats["negatives_train"] = 0
    neg_dir = NEGATIVES_TRAIN_DIR
    if not os.path.isabs(neg_dir) and neg_dir:
        neg_dir = os.path.join(BASE_DIR, neg_dir)
    if neg_dir and os.path.isdir(neg_dir):
        paired_stems = {os.path.splitext(s)[0] for s in paired}
        img_dir = os.path.join(HITL_ROOT, "images", "train")
        lbl_dir = os.path.join(HITL_ROOT, "labels", "train")
        for name in sorted(os.listdir(neg_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS or stem in paired_stems:
                continue
            try:
                shutil.copy2(os.path.join(neg_dir, name), os.path.join(img_dir, f"{stem}.jpg"))
            except OSError:
                continue
            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w", encoding="utf-8"):
                pass
            stats["negatives_train"] += 1
        stats["train"] += stats["negatives_train"]

    _write_data_yaml()
    return stats