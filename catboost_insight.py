# -*- coding: utf-8 -*-
"""Оценка цены CatBoost из репозитория parser2 (avby_price_model.cbm)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

_BASE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_PARSER2 = os.path.normpath(os.path.join(_BASE, "..", "parser2"))

_model = None
_meta: Optional[dict] = None


def _parser2_dir() -> str:
    return os.environ.get("PARSER2_DIR", _DEFAULT_PARSER2)


def model_paths() -> tuple[str, str]:
    root = _parser2_dir()
    return (
        os.path.join(root, "avby_price_model.cbm"),
        os.path.join(root, "avby_price_model_features.json"),
    )


def catboost_available() -> bool:
    cbm, feat = model_paths()
    return os.path.isfile(cbm) and os.path.isfile(feat)


def nlp_flags(text: str) -> dict[str, int]:
    t = (text or "").lower()
    return {
        "nlp_engine_bad": int(any(k in t for k in ["стук", "дымит", "масложор", "троит"])),
        "nlp_engine_fixed": int(any(k in t for k in ["капремонт", "перебрали", "новый мотор"])),
        "nlp_gearbox_bad": int(any(k in t for k in ["пинается", "рывки", "пробуксовка", "аварийный режим"])),
        "nlp_gearbox_fixed": int(any(k in t for k in ["ремонт акпп", "новая акпп", "перебрали коробку"])),
        "nlp_body_bad": int(any(k in t for k in ["гниль", "ржавчина", "дырка", "сгнил", "рыжик"])),
        "nlp_body_fixed": int(any(k in t for k in ["переварен", "варили", "заменены пороги"])),
        "nlp_service_good": int(any(k in t for k in ["обслужен", "все фильтры", "масло менялось", "то вовремя"])),
        "nlp_service_bad": int(any(k in t for k in ["требует ремонта", "нужно вложить", "под восстановление"])),
        "nlp_storage_risk": int(any(k in t for k in ["стояла год", "долго стояла", "не эксплуатировалась"])),
        "nlp_taxi_risk": int(any(k in t for k in ["такси", "яндекс", "bolt", "убер"])),
        "nlp_salon": int(any(k in t for k in ["автосалон", "автохаус", "автоцентр", "площадк"])),
    }


def _load_model():
    global _model, _meta
    if _model is not None:
        return _model, _meta
    cbm, feat_path = model_paths()
    if not os.path.isfile(cbm):
        raise FileNotFoundError(f"нет модели: {cbm}")
    with open(feat_path, encoding="utf-8") as fh:
        _meta = json.load(fh)
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("установите catboost: pip install catboost") from exc
    _model = CatBoostRegressor()
    _model.load_model(cbm)
    return _model, _meta


def _seller_type(raw: str) -> str:
    s = (raw or "").lower()
    if any(k in s for k in ["ооо", "салон", "авто", "центр", "площадк", "хаус", "дилер", "комис"]):
        return "dealer"
    return "private"


def build_feature_row(data: dict) -> dict[str, Any]:
    year = int(data.get("year") or 0)
    now = datetime.now().year
    age = max(0, now - year) if year else 0
    mileage = float(data.get("mileage") or 0)
    price_usd = float(data.get("price_usd") or 0)
    price_byn = float(data.get("price_byn") or 0)
    market = float(data.get("market_price_usd") or 0)
    desc = data.get("description") or ""
    flags = nlp_flags(desc)
    dmg = data.get("damage_report") or {}
    hits = int(dmg.get("photos_with_hits") or 0) if dmg.get("ok") else 0
    cond = max(15, min(95, 72 - hits * 8 - flags["nlp_body_bad"] * 15))
    repair = min(95, 35 + flags["nlp_body_bad"] * 25 + flags["nlp_engine_bad"] * 20 + hits * 5)

    gap = market - price_usd if market and price_usd else 0.0
    ratio = price_usd / market if market and price_usd else 1.0
    gap_pct = (gap / market * 100) if market else 0.0

    return {
        "year": year,
        "mileage": mileage,
        "engine_volume": float(data.get("engine_volume") or 0),
        "age_years": age,
        "mileage_per_year": mileage / max(age, 1),
        "desc_length": min(len(desc), 10000),
        "desc_words": len(desc.split()),
        "price_byn": price_byn,
        "market_price_usd": market,
        "price_gap": gap,
        "price_ratio": ratio,
        "price_gap_pct": gap_pct,
        "nlp_condition_score": cond,
        "nlp_repair_risk": repair,
        "brand": (data.get("brand") or "unknown").lower()[:80],
        "model": (data.get("model") or "unknown").lower()[:80],
        "engine_type": (data.get("engine_type") or "unknown").lower(),
        "gearbox": (data.get("gearbox") or "unknown").lower(),
        "body": (data.get("body") or "unknown").lower(),
        "seller_type": _seller_type(data.get("seller_raw") or data.get("seller") or ""),
        "city": (data.get("location") or data.get("city") or "unknown").lower(),
        **flags,
    }


def predict_price_insight(data: dict) -> dict:
    if not catboost_available():
        return {"ok": False, "error": f"нет CatBoost в {_parser2_dir()}"}
    try:
        model, meta = _load_model()
    except (FileNotFoundError, RuntimeError) as exc:
        return {"ok": False, "error": str(exc)}

    row = build_feature_row(data)
    features = meta.get("features") or []
    cat_feats = set(meta.get("cat_features") or [])
    import pandas as pd

    frame = pd.DataFrame([{k: row.get(k, "") for k in features}])
    for col in cat_feats:
        if col in frame.columns:
            frame[col] = frame[col].astype(str).fillna("unknown")

    pred = float(model.predict(frame)[0])
    ask = float(data.get("price_usd") or 0)
    delta = ask - pred if ask else None
    delta_pct = (delta / pred * 100) if delta is not None and pred > 0 else None

    verdict = "в рынке"
    if delta_pct is not None:
        if delta_pct <= -12:
            verdict = "ниже модели CatBoost — возможно выгодно"
        elif delta_pct >= 12:
            verdict = "выше модели CatBoost — переплата"

    return {
        "ok": True,
        "predicted_usd": round(pred),
        "ask_usd": round(ask) if ask else None,
        "delta_usd": round(delta) if delta is not None else None,
        "delta_pct": round(delta_pct, 1) if delta_pct is not None else None,
        "nlp_condition_score": row["nlp_condition_score"],
        "nlp_repair_risk": row["nlp_repair_risk"],
        "verdict_short": verdict,
        "model_path": model_paths()[0],
    }


def insight_html(insight: dict) -> str:
    if not insight or not insight.get("ok"):
        return f"<i>CatBoost: {insight.get('error', 'нет')}</i>"
    lines = [
        f"<b>CatBoost</b> (parser2): оценка <b>{insight['predicted_usd']}$</b>",
    ]
    if insight.get("ask_usd"):
        d = insight.get("delta_usd")
        p = insight.get("delta_pct")
        if d is not None and p is not None:
            lines.append(f"Объявление: {insight['ask_usd']}$ ({d:+d}$, {p:+.1f}%)")
    lines.append(insight.get("verdict_short", ""))
    lines.append(
        f"NLP-состояние: {insight.get('nlp_condition_score')}/100, "
        f"риск ремонта: {insight.get('nlp_repair_risk')}/100"
    )
    return "\n".join(lines)