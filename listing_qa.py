# -*- coding: utf-8 -*-
"""Ответы на вопросы по объявлению (reply → LLM)."""

from __future__ import annotations

import json
from typing import Any, Optional

from damage_llm import _api_config, _chat_completion, llm_available


def _compact_profile(data: dict) -> str:
    dmg = data.get("damage_report") or {}
    cb = data.get("catboost_insight") or {}
    ver = (data.get("listing_verdict") or {}).get("llm_raw") or {}
    lines = [
        f"Авто: {data.get('brand', '')} {data.get('model', '')} {data.get('year', '')}".strip(),
        f"Цена: {data.get('price_usd')} USD, пробег {data.get('mileage')} км",
        f"Описание: {(data.get('description') or '')[:1500]}",
    ]
    if cb.get("ok"):
        lines.append(
            f"CatBoost: {cb.get('predicted_usd')}$, NLP состояние {cb.get('nlp_condition_score')}/100, "
            f"риск ремонта {cb.get('nlp_repair_risk')}/100 — {cb.get('verdict_short', '')}"
        )
    if dmg.get("ok"):
        lines.append(
            f"Фото: проанализировано {dmg.get('photos_analyzed')}, с замечаниями "
            f"{dmg.get('photos_with_hits')}, кузовных {dmg.get('photos_body_analyzed')}"
        )
        for row in (dmg.get("by_class") or [])[:6]:
            lines.append(f"  - {row.get('label')}: {row.get('count')}")
        for item in (dmg.get("per_photo") or [])[:8]:
            if item.get("skipped"):
                lines.append(f"  {item.get('file')}: пропуск ({item.get('skipped')})")
                continue
            hits = item.get("hits") or []
            if hits:
                parts = [f"{h.get('label')} {h.get('confidence')}" for h in hits[:4]]
                lines.append(f"  {item.get('file')}: {', '.join(parts)}")
    if ver:
        for key in ("headline", "body_line", "price_line", "trust_line", "red_flags"):
            val = ver.get(key)
            if val:
                lines.append(f"Вердикт {key}: {val if not isinstance(val, list) else '; '.join(val[:4])}")
    scenarios = data.get("scenario_scores") or []
    for row in scenarios[:5]:
        lines.append(f"Сценарий {row.get('title')}: {row.get('score')}/100")
    return "\n".join(lines)


def answer_listing_question(
    profile: dict,
    question: str,
    *,
    quoted_text: str = "",
    timeout: int = 120,
) -> dict[str, Any]:
    if not llm_available():
        return {"ok": False, "error": "не задан ключ LLM"}
    q = (question or "").strip()
    if len(q) < 2:
        return {"ok": False, "error": "пустой вопрос"}

    prompt = (
        "Ты помощник покупателя б/у авто в Беларуси. Ответь на вопрос пользователя "
        "кратко и по делу (3–8 предложений), опираясь ТОЛЬКО на данные карточки. "
        "Если данных не хватает — скажи честно. Можно маркированный список.\n\n"
        "=== Карточка ===\n"
        f"{_compact_profile(profile)}\n\n"
    )
    if quoted_text:
        prompt += f"=== Цитата из сообщения бота ===\n{quoted_text[:2000]}\n\n"
    prompt += f"=== Вопрос ===\n{q}"

    key, base, model = _api_config()
    try:
        raw = _chat_completion(
            [{"role": "user", "content": prompt}],
            model=model,
            key=key,
            base=base,
            temperature=0.3,
            timeout=timeout,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    text = (raw or "").strip()
    if not text:
        return {"ok": False, "error": "пустой ответ LLM"}
    return {"ok": True, "text": text, "model": model}