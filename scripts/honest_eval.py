# -*- coding: utf-8 -*-
"""
Шаг 1: честная оценка. Обучение yolo26s с нуля на group-split (машины не пересекаются)
+ метрики на невиданных машинах, в сравнении с текущими весами car_rust_hitl.pt.

  python scripts/honest_eval.py --epochs 80
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.chdir(BASE)

DATA = os.path.join(BASE, "datasets", "car_rust_groupsplit", "data.yaml")
RUNS = os.path.join(BASE, "runs", "groupval")
PROJ = os.path.join(BASE, "runs", "groupval")


def evaluate(weights: str, data: str, conf: float, imgsz: int = 960, tag: str = "") -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    m = model.val(data=data, split="val", conf=conf, iou=0.58, imgsz=imgsz,
                  batch=3, device=0, plots=False, verbose=False)
    box = m.box
    out = {
        "weights": os.path.basename(weights),
        "data": os.path.basename(os.path.dirname(data)),
        "conf": conf,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50-95": round(float(box.map), 4),
        "tag": tag,
    }
    print(json.dumps(out, ensure_ascii=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    results = {"trained_run": None, "metrics": []}
    t0 = time.time()

    if not args.skip_train:
        from ultralytics import YOLO

        model = YOLO(os.path.join(BASE, "yolo26s.pt"))
        model.train(
            data=DATA,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=0,
            workers=2,
            patience=args.patience,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.05,
            cos_lr=True,
            warmup_epochs=3.0,
            seed=42,
            deterministic=True,
            cache="disk",
            single_cls=True,
            mosaic=0.35,
            mixup=0.01,
            copy_paste=0.02,
            fliplr=0.5,
            degrees=8.0,
            translate=0.08,
            scale=0.35,
            close_mosaic=15,
            project=PROJ,
            name="honest",
            exist_ok=True,
            plots=False,
            verbose=False,
            val=True,
        )
        results["trained_run"] = os.path.join(PROJ, "honest")
        print(f"[train] готово за {time.time() - t0:.0f} c")

    best = os.path.join(PROJ, "honest", "weights", "best.pt")
    shipped = os.path.join(BASE, "car_rust_hitl.pt")
    leaky_data = os.path.join(BASE, "datasets", "car_rust_hitl", "data.yaml")

    print("\n===== ЧЕСТНО: невиданные машины (group-split val) =====")
    results["metrics"].append(evaluate(best, DATA, 0.08, tag="honest_new_model"))
    # ВАЖНО: car_rust_hitl.pt обучался на всех 121 кадрах, включая val-машины этого
    # сплита, поэтому его высокий скор здесь — утечка, а не качество. Метка говорит об этом.
    results["metrics"].append(evaluate(shipped, DATA, 0.08, tag="shipped_model_LEAKED_trained_on_these_groups"))

    print("\n===== ТЕКУЩАЯ СХЕМА: val == train (утечка) =====")
    results["metrics"].append(evaluate(shipped, leaky_data, 0.08, tag="shipped_model_leaky_val"))

    print(f"\n[всего] {time.time() - t0:.0f} c")
    with open(os.path.join(PROJ, "honest_report.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
