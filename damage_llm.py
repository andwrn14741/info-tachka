# -*- coding: utf-8 -*-
"""Vision/текст LLM для коррозии и подробного разбора фото (OpenAI-совместимый API)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Optional

import requests

from damage_analysis import description_hints
from llm_env import OPENROUTER_DEFAULT_BASE, apply_llm_env_aliases

_aliases_applied = False


def _ensure_llm_env() -> None:
    global _aliases_applied
    if not _aliases_applied:
        apply_llm_env_aliases()
        _aliases_applied = True


DEFAULT_MODEL = "z-ai/glm-5.3-flash"
MAX_PHOTOS = 10
JPEG_QUALITY = 85
MAX_SIDE = 1280


def _api_config() -> tuple[str, str, str]:
    _ensure_llm_env()
    key = (
        os.environ.get("DAMAGE_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    base = (os.environ.get("DAMAGE_LLM_BASE_URL") or OPENROUTER_DEFAULT_BASE).rstrip("/")
    model = (os.environ.get("DAMAGE_LLM_MODEL") or DEFAULT_MODEL).strip()
    return key, base, model


def llm_available() -> bool:
    key, _, _ = _api_config()
    return bool(key)


def _request_headers(key: str) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    referer = (os.environ.get("OPENROUTER_HTTP_REFERER") or "").strip()
    title = (os.environ.get("OPENROUTER_APP_TITLE") or "kursach-car-bot").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def _chat_completion(
    messages: list,
    *,
    model: str,
    key: str,
    base: str,
    temperature: float = 0.2,
    timeout: int = 120,
) -> str:
    payload = {"model": model, "temperature": temperature, "messages": messages}
    response = requests.post(
        f"{base}/chat/completions",
        headers=_request_headers(key),
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"]["content"]


def test_llm_connection(timeout: int = 45) -> dict:
    """Проверка ключа, URL и модели (короткий запрос)."""
    key, base, model = _api_config()
    if not key:
        return {
            "ok": False,
            "error": "нет ключа (llm_api / DAMAGE_LLM_API_KEY)",
            "model": model,
            "base_url": base,
        }
    try:
        text = _chat_completion(
            [{"role": "user", "content": 'Ответь одним словом: "ок"'}],
            model=model,
            key=key,
            base=base,
            temperature=0,
            timeout=timeout,
        )
        return {
            "ok": True,
            "model": model,
            "base_url": base,
            "reply": (text or "").strip()[:80],
        }
    except requests.RequestException as exc:
        detail = ""
        if hasattr(exc, "response") and exc.response is not None:
            try:
                detail = exc.response.text[:400]
            except Exception:
                pass
        return {"ok": False, "error": str(exc), "detail": detail, "model": model, "base_url": base}


def _encode_image(path: str) -> str:
    b64, _sw, _sh, _ow, _oh = encode_image_for_vision(path)
    return b64


def encode_image_for_vision(path: str) -> tuple[str, int, int, int, int]:
    """JPEG base64 и размеры: (отправленные w,h, исходные ow,oh)."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        ow, oh = img.size
        scale = min(1.0, MAX_SIDE / max(ow, oh))
        if scale < 1.0:
            img = img.resize((int(ow * scale), int(oh * scale)), Image.Resampling.LANCZOS)
        sw, sh = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    return b64, sw, sh, ow, oh


def _summary_suggests_rust(text: str) -> bool:
    t = (text or "").lower()
    return any(
        k in t
        for k in (
            "ржав",
            "корроз",
            "вздут",
            "окисл",
            "скол",
            "прожил",
        )
    )


def _box_to_orig(
    raw: dict,
    *,
    sent_w: int,
    sent_h: int,
    orig_w: int,
    orig_h: int,
) -> Optional[dict]:
    if isinstance(raw.get("bbox"), (list, tuple)) and len(raw["bbox"]) >= 4:
        bx = raw["bbox"]
        raw = dict(raw)
        raw.setdefault("x1", bx[0])
        raw.setdefault("y1", bx[1])
        raw.setdefault("x2", bx[2])
        raw.setdefault("y2", bx[3])
    if "width" in raw and "height" in raw and "x" in raw and "y" in raw:
        try:
            raw = dict(raw)
            raw["x1"] = float(raw["x"])
            raw["y1"] = float(raw["y"])
            raw["x2"] = float(raw["x"]) + float(raw["width"])
            raw["y2"] = float(raw["y"]) + float(raw["height"])
        except (TypeError, ValueError):
            pass
    try:
        x1 = float(raw.get("x1", raw.get("left", 0)))
        y1 = float(raw.get("y1", raw.get("top", 0)))
        x2 = float(raw.get("x2", raw.get("right", 0)))
        y2 = float(raw.get("y2", raw.get("bottom", 0)))
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    if max(x1, y1, x2, y2) <= 1.0:
        x1, x2 = x1 * sent_w, x2 * sent_w
        y1, y2 = y1 * sent_h, y2 * sent_h
    elif max(x1, y1, x2, y2) <= 100.0:
        x1, x2 = x1 / 100.0 * sent_w, x2 / 100.0 * sent_w
        y1, y2 = y1 / 100.0 * sent_h, y2 / 100.0 * sent_h

    sx = orig_w / max(sent_w, 1)
    sy = orig_h / max(sent_h, 1)
    ox1 = int(max(0, min(orig_w - 1, round(x1 * sx))))
    oy1 = int(max(0, min(orig_h - 1, round(y1 * sy))))
    ox2 = int(max(ox1 + 1, min(orig_w, round(x2 * sx))))
    oy2 = int(max(oy1 + 1, min(orig_h, round(y2 * sy))))
    conf = raw.get("confidence", raw.get("conf", 0.5))
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        conf = 0.5
    note = str(raw.get("note") or raw.get("label") or "")[:200]
    return {
        "x1": ox1,
        "y1": oy1,
        "x2": ox2,
        "y2": oy2,
        "confidence": round(max(0.0, min(1.0, conf)), 2),
        "note": note,
    }


def _rust_boxes_prompt(sent_w: int, sent_h: int) -> str:
    return (
        "Ты эксперт по осмотру кузова б/у авто. На фото объявления найди только "
        "реальную коррозию/ржавчину **на металле кузова** (пороги, арки, двери, капот, кромки).\n"
        "НЕ отмечай: пластик бампера, хром, **фары и стёкла оптики**, решётка, отражения в краске, "
        "грязь, асфальт, фон, салон. На фарах ржавчины не бывает — не создавай там bbox.\n"
        f"Размер изображения для координат: ширина={sent_w} px, высота={sent_h} px. "
        "Начало координат (0,0) — левый верхний угол, ось Y вниз.\n"
        "Если видишь ржавчину — обязательно добавь хотя бы один bbox в boxes "
        "(без bbox ответ неполный).\n"
        "Верни ТОЛЬКО JSON (без markdown):\n"
        "{\n"
        '  "summary_ru": "1-3 предложения",\n'
        '  "shot_type": "exterior|interior|other",\n'
        '  "rust_on_body": true или false,\n'
        '  "boxes": [\n'
        '    {"x1": число, "y1": число, "x2": число, "y2": число, '
        '"confidence": 0.0-1.0, "note": "зона кузова"}\n'
        "  ]\n"
        "}\n"
        "x1,y1 — левый верхний угол bbox, x2,y2 — правый нижний; bbox плотно вокруг пятна ржавчины, "
        f"пиксели 0…{sent_w} × 0…{sent_h}. "
        "Если ржавчины нет — boxes: []."
    )


def _rust_boxes_retry_prompt(sent_w: int, sent_h: int, summary: str) -> str:
    hint = (summary or "").strip()[:400]
    return (
        "На том же фото уже есть описание дефекта. Верни ТОЛЬКО JSON:\n"
        '{"boxes":[{"x1":число,"y1":число,"x2":число,"y2":число,'
        '"confidence":0.0-1.0,"note":"зона"}]}\n'
        f"Размер кадра: {sent_w}×{sent_h} px, (0,0) сверху слева.\n"
        f"Описание: {hint or 'ржавчина на кузове'}\n"
        "Найди bbox вокруг каждого видимого пятна ржавчины. Без фар и стёкол."
    )


def _parse_llm_boxes(
    parsed: dict,
    *,
    sent_w: int,
    sent_h: int,
    orig_w: int,
    orig_h: int,
) -> list[dict]:
    boxes_in = parsed.get("boxes") or parsed.get("detections") or []
    boxes: list[dict] = []
    if isinstance(boxes_in, list):
        for item in boxes_in:
            if not isinstance(item, dict):
                continue
            b = _box_to_orig(item, sent_w=sent_w, sent_h=sent_h, orig_w=orig_w, orig_h=orig_h)
            if b:
                boxes.append(b)
    return boxes


def _iou_box(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def compare_rust_box_sets(
    boxes_a: list[dict],
    boxes_b: list[dict],
    *,
    iou_threshold: float = 0.32,
) -> dict:
    """Сопоставление боксов двух моделей по IoU."""
    used_b: set[int] = set()
    matched_a: set[int] = set()
    matches: list[dict] = []
    for i, ba in enumerate(boxes_a):
        best_j, best_iou = -1, 0.0
        for j, bb in enumerate(boxes_b):
            if j in used_b:
                continue
            iou = _iou_box(ba, bb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_threshold:
            used_b.add(best_j)
            matched_a.add(i)
            matches.append({
                "iou": round(best_iou, 3),
                "index_a": i,
                "index_b": best_j,
                "a": ba,
                "b": boxes_b[best_j],
            })
    only_a = [boxes_a[i] for i in range(len(boxes_a)) if i not in matched_a]
    only_b = [boxes_b[j] for j in range(len(boxes_b)) if j not in used_b]
    return {
        "matches": matches,
        "only_a": only_a,
        "only_b": only_b,
        "agreement": len(matches),
        "count_a": len(boxes_a),
        "count_b": len(boxes_b),
    }


def detect_rust_boxes_vision(
    path: str,
    *,
    model: Optional[str] = None,
    timeout: int = 150,
) -> dict:
    """
    Vision LLM: боксы ржавчины на кузове (координаты в пикселях исходного файла).
    """
    key, base, default_model = _api_config()
    model = (model or default_model).strip()
    if not key:
        return {"ok": False, "error": "не задан llm_api / DAMAGE_LLM_API_KEY", "model": model}
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "нет файла", "model": model}

    try:
        b64, sw, sh, ow, oh = encode_image_for_vision(path)
    except OSError as exc:
        return {"ok": False, "error": f"не открыть фото: {exc}", "model": model}

    prompt = _rust_boxes_prompt(sw, sh)
    detail = _vision_detail()
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
        },
    ]
    try:
        raw = _chat_completion(
            [{"role": "user", "content": content}],
            model=model,
            key=key,
            base=base,
            temperature=0.15,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {"ok": False, "error": f"LLM: {exc}", "model": model}

    parsed = _parse_json_block(raw)

    summary_ru = (parsed.get("summary_ru") or "").strip()
    rust_on_body = bool(parsed.get("rust_on_body")) or _summary_suggests_rust(summary_ru)
    boxes = _parse_llm_boxes(parsed, sent_w=sw, sent_h=sh, orig_w=ow, orig_h=oh)

    if rust_on_body and not boxes:
        try:
            retry_content = [
                {"type": "text", "text": _rust_boxes_retry_prompt(sw, sh, summary_ru)},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
                },
            ]
            retry_raw = _chat_completion(
                [{"role": "user", "content": retry_content}],
                model=model,
                key=key,
                base=base,
                temperature=0.1,
                timeout=timeout,
            )
            retry_parsed = _parse_json_block(retry_raw)
            boxes = _parse_llm_boxes(retry_parsed, sent_w=sw, sent_h=sh, orig_w=ow, orig_h=oh)
        except requests.RequestException:
            pass

    boxes = filter_spurious_glm_boxes(path, boxes)

    return {
        "ok": True,
        "model": model,
        "file": os.path.basename(path),
        "orig_size": (ow, oh),
        "sent_size": (sw, sh),
        "summary_ru": summary_ru,
        "shot_type": parsed.get("shot_type") or "",
        "rust_on_body": rust_on_body,
        "boxes": boxes,
        "llm_raw": parsed,
        "llm_text": (raw or "")[:4000],
    }


def detect_rust_boxes_glm(path: str, *, timeout: int = 150) -> dict:
    """Обёртка: модель из DAMAGE_LLM_MODEL / llm."""
    return detect_rust_boxes_vision(path, timeout=timeout)


def detect_rust_boxes_compare(
    path: str,
    *,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    timeout: int = 180,
) -> dict:
    """Параллельный прогон двух vision-моделей и сравнение боксов."""
    _ensure_llm_env()
    _, _, default = _api_config()
    ma = (model_a or os.environ.get("GLM_RUST_MODEL_A") or default).strip()
    mb = (
        model_b
        or os.environ.get("GLM_RUST_MODEL_B")
        or "deepseek/deepseek-v4.1-flash-1017"
    ).strip()

    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: dict[str, dict] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(detect_rust_boxes_vision, path, model=ma, timeout=timeout): "a",
            pool.submit(detect_rust_boxes_vision, path, model=mb, timeout=timeout): "b",
        }
        for fut in as_completed(futs):
            slot = futs[fut]
            try:
                results[slot] = fut.result()
            except Exception as exc:
                results[slot] = {"ok": False, "error": str(exc), "model": ma if slot == "a" else mb}
            if not results[slot].get("ok"):
                errors.append(f"{results[slot].get('model')}: {results[slot].get('error')}")

    ra = results.get("a") or {"ok": False, "error": "нет ответа A", "model": ma}
    rb = results.get("b") or {"ok": False, "error": "нет ответа B", "model": mb}
    compare = {}
    if ra.get("ok") and rb.get("ok"):
        compare = compare_rust_box_sets(ra.get("boxes") or [], rb.get("boxes") or [])

    ok = ra.get("ok") or rb.get("ok")
    return {
        "ok": ok,
        "model_a": ma,
        "model_b": mb,
        "result_a": ra,
        "result_b": rb,
        "compare": compare,
        "errors": errors,
    }


def _parse_json_block(text: str) -> dict:
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _vision_detail() -> str:
    v = (os.environ.get("DAMAGE_LLM_VISION_DETAIL") or "high").strip().lower()
    return "high" if v in ("high", "auto") else "low"


def _build_photo_prompt(description: str, files_list: list[str], *, detailed: bool) -> str:
    base = (
        "Ты оцениваешь фото из объявления о продаже автомобиля в Беларуси. "
        "Игнорируй салон, педали, руль, стёкла и отражения — нас интересует "
        "коррозия/ржавчина и повреждения кузова: пороги, арки, двери, капот, багажник, кромки.\n\n"
        f"Файлы фото по порядку: {', '.join(files_list)}\n"
        f"Текст объявления: {description[:2500] or '(пусто)'}\n\n"
    )
    if detailed:
        return base + (
            "Дай подробный разбор. Ответь ТОЛЬКО JSON без markdown:\n"
            "{\n"
            '  "summary_ru": "4-7 предложений для покупателя",\n'
            '  "rust_on_body": true или false,\n'
            '  "rust_severity": "none|light|moderate|severe",\n'
            '  "confidence": число 0..1,\n'
            '  "description_consistency": "matches|contradicts|unclear",\n'
            '  "description_note": "если текст продавца не бьётся с фото",\n'
            '  "hidden_risks": ["кратко", "..."],\n'
            '  "buyer_advice": "1-3 предложения",\n'
            '  "per_photo": [\n'
            '    {"file": "имя.jpg", "shot": "exterior|interior|under|other", '
            '"rust_visible": true|false, "severity": "none|light|moderate|severe", '
            '"zones": ["порог", "арка"], "note": "одна-две строки"}\n'
            "  ]\n"
            "}"
        )
    return base + (
        "Ответь ТОЛЬКО JSON без markdown:\n"
        "{\n"
        '  "summary_ru": "краткий вывод 2-4 предложения",\n'
        '  "rust_on_body": true или false,\n'
        '  "confidence": число 0..1,\n'
        '  "per_photo": [\n'
        '    {"file": "имя.jpg", "shot": "exterior|interior|other", '
        '"rust_visible": true|false, "note": "одна строка"}\n'
        "  ]\n"
        "}"
    )


def _report_from_parsed(parsed: dict, paths: list, model: str, hints: list, *, detailed: bool) -> dict:
    per = []
    rust_photos = 0
    for i, path in enumerate(paths):
        name = os.path.basename(path)
        row = {}
        if isinstance(parsed.get("per_photo"), list) and i < len(parsed["per_photo"]):
            row = parsed["per_photo"][i] if isinstance(parsed["per_photo"][i], dict) else {}
        shot = str(row.get("shot") or "other").lower()
        rust_vis = bool(row.get("rust_visible"))
        if shot == "interior":
            rust_vis = False
        if rust_vis:
            rust_photos += 1
        per.append({
            "file": name,
            "hits": (
                [{
                    "class": "llm_rust",
                    "label": "ржавчина (LLM)",
                    "confidence": round(float(parsed.get("confidence", 0.7)), 2),
                }]
                if rust_vis
                else []
            ),
            "heuristic_score": None,
            "llm_shot": shot,
            "llm_note": row.get("note") or "",
            "llm_severity": row.get("severity") or "",
            "llm_zones": row.get("zones") or [],
        })

    summary = (parsed.get("summary_ru") or "").strip()
    rust_body = bool(parsed.get("rust_on_body"))
    if not summary:
        if rust_body:
            summary = (
                f"На фото кузова видна ржавчина (оценка ~{float(parsed.get('confidence', 0.6)):.0%})."
            )
        else:
            summary = "Явной ржавчины на кузове по этим снимкам не видно (оценка LLM)."

    title = "Подробный анализ LLM" if detailed else "Анализ LLM"
    lines = [f"<b>{title}</b> ({model})", summary]
    if parsed.get("rust_severity"):
        lines.append(f"Степень: <b>{parsed['rust_severity']}</b>")
    if rust_photos:
        lines.insert(2, f"Ржавчина на кузове: <b>{rust_photos}</b> из <b>{len(paths)}</b> фото")
    if parsed.get("description_note"):
        lines.append(f"<i>Текст объявления:</i> {parsed['description_note']}")
    if parsed.get("buyer_advice"):
        lines.append(parsed["buyer_advice"])
    risks = parsed.get("hidden_risks") or []
    if risks:
        lines.append("<b>Риски по фото:</b> " + "; ".join(str(r) for r in risks[:5]))
    if hints:
        lines.append("")
        lines.append("<i>Подсказки из текста</i>: " + "; ".join(hints))

    by_class = []
    if rust_body or rust_photos:
        by_class.append({"class": "llm_rust", "label": "ржавчина (LLM)", "count": rust_photos or 1})

    return {
        "ok": True,
        "engine": "llm",
        "photos_analyzed": len(paths),
        "photos_with_hits": rust_photos,
        "detection_count": rust_photos,
        "by_class": by_class,
        "per_photo": per,
        "description_hints": hints,
        "max_heuristic_score": None,
        "summary_html": "\n".join(lines),
        "llm_raw": parsed,
    }


def analyze_photos_llm(
    photo_paths: list,
    *,
    description: str = "",
    max_photos: int = MAX_PHOTOS,
    timeout: int = 150,
    detailed: bool = True,
) -> dict:
    """Отчёт в формате damage_analysis (совместим с YOLO)."""
    key, base, model = _api_config()
    if not key:
        return {"ok": False, "error": "не задан llm_api / DAMAGE_LLM_API_KEY"}

    try:
        max_photos = int(os.environ.get("DAMAGE_LLM_MAX_PHOTOS") or max_photos)
    except ValueError:
        pass
    paths = [p for p in photo_paths if p and os.path.isfile(p)][: max(1, max_photos)]
    if not paths:
        return {"ok": False, "error": "нет фото для анализа"}

    hints = description_hints(description)
    files_list = [os.path.basename(p) for p in paths]
    content = [{
        "type": "text",
        "text": _build_photo_prompt(description, files_list, detailed=detailed),
    }]
    detail = _vision_detail()
    for path in paths:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_encode_image(path)}", "detail": detail},
        })

    try:
        raw = _chat_completion(
            [{"role": "user", "content": content}],
            model=model,
            key=key,
            base=base,
            temperature=0.2,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {"ok": False, "error": f"LLM: {exc}"}

    parsed = _parse_json_block(raw)
    return _report_from_parsed(parsed, paths, model, hints, detailed=detailed)


def _note_is_headlight_only(note: str) -> bool:
    n = (note or "").lower()
    if any(k in n for k in ("оптика", "стекл", "headlight", "lens", "фонар")):
        return True
    if "фара" not in n:
        return False
    if any(p in n for p in ("над", "у фар", "около фар", "возле фар", "над фар")):
        return False
    return any(p in n for p in ("на фар", "фара ", "фаре ", "фарах", "фару", "в фар"))


def _box_metrics(rgb, det: dict) -> dict:
    import numpy as np

    ih, iw = rgb.shape[:2]
    x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(iw, x2), min(ih, y2)
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return {"cx": 0.5, "cy": 0.5, "rust_ratio": 0.0, "lens_like": 1.0, "bw": 0, "bh": 0}
    cx = (x1 + x2) / 2.0 / iw
    cy = (y1 + y2) / 2.0 / ih
    from rust_infer_filters import rust_hue_ratio_rgb

    rust_ratio = rust_hue_ratio_rgb(rgb, (x1, y1, x2, y2))
    import cv2

    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    lens_like = float(((val > 192) & (sat < 58)).mean())
    return {
        "cx": cx,
        "cy": cy,
        "rust_ratio": rust_ratio,
        "lens_like": lens_like,
        "bw": (x2 - x1) / max(iw, 1),
        "bh": (y2 - y1) / max(ih, 1),
    }


def filter_spurious_glm_boxes(image_path: str, detections: list[dict]) -> list[dict]:
    if not detections:
        return detections
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return detections
    try:
        rgb = np.array(Image.open(image_path).convert("RGB"))
    except OSError:
        return detections
    kept: list[dict] = []
    for det in detections:
        conf = float(det.get("confidence", 0) or 0)
        m = _box_metrics(rgb, det)
        note = (det.get("note") or "").lower()

        in_headlight_zone = m["cy"] > 0.48 and (m["cx"] < 0.36 or m["cx"] > 0.64)
        hood_edge = any(k in note for k in ("капот", "кромк", "hood"))
        if in_headlight_zone and not hood_edge and (conf < 0.72 or m["lens_like"] > 0.22):
            continue
        if in_headlight_zone and hood_edge and conf < 0.55:
            continue
        if m["lens_like"] > 0.38 and m["rust_ratio"] < 0.055:
            continue
        body_zone_note = any(
            k in note for k in ("капот", "кромк", "порог", "арк", "двер", "крыл", "rust")
        )
        if m["rust_ratio"] < 0.028 and conf < 0.78:
            if not (conf >= 0.8 and body_zone_note):
                continue
        if _note_is_headlight_only(note):
            continue
        kept.append(det)
    return kept