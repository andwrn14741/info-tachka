# -*- coding: utf-8 -*-
"""Итоговый вердикт по объявлению: GLM + описание + YOLO + сценарные баллы."""

from __future__ import annotations

import json
from typing import Any, Optional

from damage_llm import _api_config, _chat_completion, _parse_json_block, llm_available

try:
    from catboost_insight import predict_price_insight
except ImportError:
    predict_price_insight = None  # type: ignore[assignment]


def _damage_digest(report: dict) -> str:
    if not report or not report.get("ok"):
        return f"Анализ фото: нет данных ({report.get('error', 'не выполнялся')})."
    lines = [
        f"Движок: {report.get('engine', '?')}",
        f"Фото: {report.get('photos_analyzed', 0)}, с замечаниями: {report.get('photos_with_hits', 0)}",
    ]
    raw = report.get("llm_raw") or {}
    if raw.get("rust_severity"):
        lines.append(f"Степень ржавчины (LLM vision): {raw.get('rust_severity')}")
    if raw.get("description_consistency"):
        lines.append(f"Согласованность с текстом: {raw.get('description_consistency')}")
    for row in report.get("by_class") or []:
        lines.append(f"- {row.get('label')}: {row.get('count')}")
    summary = (report.get("summary_html") or "").replace("<b>", "").replace("</b>", "")
    summary = summary.replace("<i>", "").replace("</i>", "").replace("\n", " ")
    if summary:
        lines.append("Сводка: " + summary[:1200])
    per = report.get("per_photo") or []
    notes = []
    for item in per[:14]:
        if item.get("skipped"):
            continue
        note = item.get("llm_note") or item.get("note") or ""
        hits = item.get("hits") or []
        if hits or note:
            notes.append(f"{item.get('file')}: {note or hits}")
    if notes:
        lines.append("По кадрам: " + "; ".join(notes[:8]))
    return "\n".join(lines)


def _catboost_digest(data: dict) -> str:
    if predict_price_insight is None:
        return "CatBoost: модуль недоступен."
    insight = data.get("catboost_insight")
    if not insight:
        insight = predict_price_insight(data)
    if not insight.get("ok"):
        return f"CatBoost: {insight.get('error', 'нет оценки')}."
    lines = [
        f"Оценка модели parser2: {insight.get('predicted_usd')}$",
        insight.get("verdict_short") or "",
        f"NLP-состояние {insight.get('nlp_condition_score')}/100, "
        f"риск ремонта {insight.get('nlp_repair_risk')}/100",
    ]
    if insight.get("ask_usd") and insight.get("delta_pct") is not None:
        lines.append(
            f"Цена в объявлении {insight['ask_usd']}$ "
            f"({insight.get('delta_usd'):+d}$, {insight.get('delta_pct'):+.1f}% к модели)"
        )
    return "\n".join(lines)


def _scenario_digest(scenario_rows: list[dict]) -> str:
    if not scenario_rows:
        return "Сценарные баллы не переданы."
    lines = ["Сценарные баллы (эвристика), 0–100:"]
    for row in scenario_rows:
        lines.append(
            f"- {row.get('title', '?')}: {row.get('score', '?')}/100 — {row.get('verdict', '')}"
        )
    return "\n".join(lines)


def _listing_facts(data: dict) -> str:
    parts = [
        f"Марка/модель: {data.get('brand', '')} {data.get('model', '')}".strip(),
        f"Год: {data.get('year', '?')}",
        f"Пробег: {data.get('mileage', '?')} км",
        f"Цена: {data.get('price_usd', '?')} USD",
        f"Кузов: {data.get('body', '?')}",
        f"Двигатель: {data.get('engine_volume', '?')} л, {data.get('power_hp', '?')} л.с.",
        f"КПП: {data.get('gearbox', '?')}, привод: {data.get('drive', '?')}",
    ]
    return "\n".join(parts)


def generate_listing_verdict(
    data: dict,
    *,
    scenario_rows: Optional[list[dict]] = None,
    timeout: int = 150,
) -> dict:
    if not llm_available():
        return {"ok": False, "error": "не задан ключ LLM (llm_api / DAMAGE_LLM_API_KEY)"}

    description = (data.get("description") or "").strip()
    damage = data.get("damage_report") or {}
    scenarios = scenario_rows if scenario_rows is not None else data.get("scenario_scores") or []

    prompt = (
        "Ты эксперт по б/у автомобилям в Беларуси. Собери ИТОГОВЫЙ вердикт для покупателя.\n"
        "Учитывай ВСЕ источники: текст объявления, компьютерный анализ фото (YOLO/vision), "
        "сценарные баллы и оценку цены CatBoost из parser2.\n\n"
        "=== Автомобиль ===\n"
        f"{_listing_facts(data)}\n\n"
        "=== Описание продавца ===\n"
        f"{description[:4000] or '(пусто)'}\n\n"
        "=== Анализ фото (коррозия/кузов) ===\n"
        f"{_damage_digest(damage)}\n\n"
        "=== CatBoost (цена parser2) ===\n"
        f"{_catboost_digest(data)}\n\n"
        "=== Сценарные баллы ===\n"
        f"{_scenario_digest(scenarios)}\n\n"
        "Ответь ТОЛЬКО JSON (без markdown). Пиши коротко, без воды, на русском.\n"
        "{\n"
        '  "headline": "1 предложение — брать / осторожно / не брать",\n'
        '  "risk_level": "low|medium|high",\n'
        '  "price_line": "1 строка: цена vs CatBoost/рынок",\n'
        '  "body_line": "1 строка: ржавчина/кузов по YOLO и фото",\n'
        '  "trust_line": "1 строка: доверие к тексту объявления",\n'
        '  "use_case": "для кого ок: дача / семья / не советую — 1 короткая фраза",\n'
        '  "red_flags": ["до 4 коротких пунктов"],\n'
        '  "before_buy": ["до 4 пунктов осмотра"]\n'
        "}"
    )

    key, base, model = _api_config()
    try:
        raw = _chat_completion(
            [{"role": "user", "content": prompt}],
            model=model,
            key=key,
            base=base,
            temperature=0.25,
            timeout=timeout,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    parsed = _parse_json_block(raw)
    headline = (parsed.get("headline") or parsed.get("verdict_ru") or "").strip()
    if not headline:
        return {"ok": False, "error": "пустой ответ модели", "llm_raw": parsed}

    risk = (parsed.get("risk_level") or "").strip().lower()
    risk_ru = {"low": "низкий", "medium": "средний", "high": "высокий"}.get(risk, risk or "—")
    risk_icon = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(risk, "⚪")

    lines = [
        f"<b>Итог</b> {risk_icon} риск <b>{risk_ru}</b>",
        headline,
    ]
    price_line = (parsed.get("price_line") or "").strip()
    body_line = (parsed.get("body_line") or parsed.get("rust_verdict") or "").strip()
    trust_line = (parsed.get("trust_line") or parsed.get("description_trust") or "").strip()
    use_case = (parsed.get("use_case") or parsed.get("best_use_case") or "").strip()

    if price_line:
        lines.extend(["", f"<b>💰 Цена</b>\n{price_line}"])
    if body_line:
        lines.extend(["", f"<b>🔧 Кузов</b>\n{body_line}"])
    if trust_line:
        lines.extend(["", f"<b>📝 Текст</b>\n{trust_line}"])
    if use_case:
        lines.extend(["", f"<b>👤 Кому</b>\n{use_case}"])

    flags = parsed.get("red_flags") or []
    if flags:
        lines.extend(["", "<b>⚠️ Риски</b>"])
        for f in flags[:4]:
            lines.append(f"• {f}")
    checks = parsed.get("before_buy") or parsed.get("before_buy_checklist") or []
    if checks:
        lines.extend(["", "<b>✅ Осмотреть</b>"])
        for c in checks[:4]:
            lines.append(f"• {c}")

    lines.append("")
    lines.append(f"<i>Модель: {model}</i>")

    return {
        "ok": True,
        "model": model,
        "summary_html": "\n".join(lines),
        "llm_raw": parsed,
    }


def verdict_block_html(verdict: dict) -> str:
    if not verdict:
        return ""
    if not verdict.get("ok"):
        return f"<i>Вердикт LLM: {verdict.get('error', 'недоступен')}</i>"
    return verdict.get("summary_html") or ""