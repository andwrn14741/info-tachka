# -*- coding: utf-8 -*-
"""Обучение лёгкого классификатора салон vs кузов снаружи → models/interior_clf.joblib."""

from __future__ import annotations

import argparse
import os
import random
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from rust_infer_filters import frame_feature_vector, is_likely_exterior  # noqa: E402


def _collect_images(root: str, limit: int) -> list[str]:
    out: list[str] = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                out.append(os.path.join(dirpath, name))
                if len(out) >= limit:
                    return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--neg-dir",
        default=os.path.join(BASE, "datasets", "car_rust_hitl", "negatives_inbox"),
    )
    ap.add_argument(
        "--pos-dir",
        default=os.path.join(BASE, "datasets", "car_rust_hitl", "images", "train"),
    )
    ap.add_argument("--limit-neg", type=int, default=500)
    ap.add_argument("--limit-pos", type=int, default=500)
    ap.add_argument(
        "--out",
        default=os.path.join(BASE, "models", "interior_clf.joblib"),
    )
    args = ap.parse_args()

    from PIL import Image
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    neg_paths = _collect_images(args.neg_dir, args.limit_neg)
    pos_paths = _collect_images(args.pos_dir, args.limit_pos)
    if len(neg_paths) < 10 or len(pos_paths) < 10:
        raise SystemExit(f"мало данных: neg={len(neg_paths)} pos={len(pos_paths)}")

    X, y = [], []
    for path in neg_paths:
        rgb = np.array(Image.open(path).convert("RGB"))
        X.append(frame_feature_vector(rgb))
        y.append(1)
    for path in pos_paths:
        rgb = np.array(Image.open(path).convert("RGB"))
        if not is_likely_exterior(rgb):
            continue
        X.append(frame_feature_vector(rgb))
        y.append(0)

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int32)
    idx = list(range(len(y)))
    random.shuffle(idx)
    X, y = X[idx], y[idx]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    scores = cross_val_score(pipe, X, y, cv=min(5, max(2, len(y) // 20)), scoring="roc_auc")
    pipe.fit(X, y)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(pipe, args.out)
    print(f"saved {args.out}")
    print(f"samples interior={len(neg_paths)} exterior={len(pos_paths)}")
    print(f"cv roc_auc mean={scores.mean():.3f} (+/- {scores.std():.3f})")


if __name__ == "__main__":
    main()