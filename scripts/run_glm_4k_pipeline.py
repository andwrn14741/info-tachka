# -*- coding: utf-8 -*-
"""CLI: GLM→4K→YOLO. Пример:
  python scripts/run_glm_4k_pipeline.py label --max 50
  python scripts/run_glm_4k_pipeline.py sync
  python scripts/run_glm_4k_pipeline.py compare
  python scripts/run_glm_4k_pipeline.py plot
"""
from __future__ import annotations

import argparse
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.chdir(BASE)


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("label", help="GLM разметка images_4k$")
    a.add_argument("--max", type=int, default=0)
    a.add_argument("--redo", action="store_true")
    sub.add_parser("sync", help="собрать car_rust_hitl")
    sub.add_parser("compare", help="сверка YOLO vs GLM")
    sub.add_parser("plot", help="график results.csv")
    sub.add_parser("stats", help="manifest stats")
    args = p.parse_args()

    from glm_4k_train_pipeline import (
        compare_yolo_with_glm,
        label_all_with_glm,
        manifest_stats,
        plot_training_curves,
        sync_hitl_dataset_from_4k_glm,
    )

    if args.cmd == "label":
        r = label_all_with_glm(max_images=args.max, redo=args.redo, log=print)
    elif args.cmd == "sync":
        r = sync_hitl_dataset_from_4k_glm(log=print)
    elif args.cmd == "compare":
        r = compare_yolo_with_glm(log=print)
    elif args.cmd == "plot":
        r = plot_training_curves()
    else:
        r = manifest_stats()
    print(r)
    return 0 if r.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())