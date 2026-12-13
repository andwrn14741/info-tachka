# -*- coding: utf-8 -*-
"""Разбор объявлений auto.kufar.by из JSON, вшитого в HTML страницы."""

from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import urlparse

KUFAR_RMS_BASE = "https://rms.kufar.by/v1"
# В JSON только path; отдаём картинки через /gallery/ (полный размер), не /images/ (404)
KUFAR_IMG_GALLERY = f"{KUFAR_RMS_BASE}/gallery/"
KUFAR_HOSTS = ("kufar.by", "www.kufar.by", "auto.kufar.by")

# /vi/123 или /vi/cars/123 (новая вёрстка auto.kufar.by), также /item/123
KUFAR_URL_RE = re.compile(
    r"https?://(?:auto\.|www\.)?kufar\.by/(?:vi(?:/[a-z0-9_-]+)?|item)/(\d+)",
    re.I,
)

GEARBOX_MAP = {
    "механическая": "механика",
    "механика": "механика",
    "автоматическая": "автомат",
    "автомат": "автомат",
    "робот": "робот",
    "вариатор": "вариатор",
    "dsg": "dsg",
}

ENGINE_MAP = {
    "бензин": "бензин",
    "дизель": "дизель",
    "гибрид": "гибрид",
    "электро": "электро",
    "электричество": "электро",
}

DRIVE_MAP = {
    "передний": "передний привод",
    "задний": "задний привод",
    "полный": "полный привод",
}

BODY_MAP = {
    "седан": "седан",
    "универсал": "универсал",
    "хэтчбек": "хэтчбек",
    "хетчбек": "хэтчбек",
    "внедорожник": "внедорожник",
    "кроссовер": "кроссовер",
    "минивэн": "минивэн",
    "купе": "купе",
    "лифтбек": "лифтбек",
    "кабриолет": "кабриолет",
    "пикап": "пикап",
}


def is_kufar_url(url: str) -> bool:
    try:
        host = (urlparse(url).netloc or "").lower().split(":")[0]
    except Exception:
        return False
    return any(host == h or host.endswith("." + h) for h in KUFAR_HOSTS) and bool(KUFAR_URL_RE.search(url))


def kufar_id_from_url(url: str) -> Optional[str]:
    match = KUFAR_URL_RE.search(url or "")
    return match.group(1) if match else None


def _param(params: list, key: str) -> Optional[dict]:
    for item in params or []:
        if item.get("p") == key:
            return item
    return None


def _param_label(params: list, key: str) -> str:
    row = _param(params, key)
    if not row:
        return ""
    vl = row.get("vl")
    if vl not in (None, "", []):
        if isinstance(vl, list):
            return ", ".join(str(x) for x in vl)
        return str(vl).strip()
    value = row.get("v")
    if value in (None, ""):
        return ""
    return str(value).strip()


def _money_minor(value) -> Optional[int]:
    """Цены Kufar в JSON хранятся в «копейках» (×100)."""
    if value in (None, ""):
        return None
    try:
        amount = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not amount:
        return None
    major = amount // 100
    return None if major <= 0 else major


def _map_text(value: str, mapping: dict) -> Optional[str]:
    if not value:
        return None
    lower = value.strip().lower()
    for key, mapped in mapping.items():
        if key in lower:
            return mapped
    return lower


def _parse_engine_volume(label: str) -> Optional[float]:
    if not label:
        return None
    match = re.search(r"(\d+[.,]\d+)\s*л", label.lower())
    if match:
        return float(match.group(1).replace(",", "."))
    return None


def extract_kufar_ad(html: str, listing_id: str) -> Optional[dict]:
    """Достаёт объект объявления из встроенного JSON по list_id."""
    needle = f'"list_id":{listing_id}'
    pos = html.find(needle)
    if pos < 0:
        needle = f'"list_id": {listing_id}'
        pos = html.find(needle)
    if pos < 0:
        return None

    start = html.rfind('{"account', 0, pos)
    if start < 0:
        start = html.rfind('{"account_id', 0, pos)
    if start < 0:
        return None

    depth = 0
    end = start
    in_str = False
    esc = False
    for index in range(start, min(len(html), start + 120_000)):
        ch = html[index]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break

    try:
        return json.loads(html[start:end])
    except (ValueError, TypeError):
        return None


def kufar_image_url(path: str) -> str:
    path = (path or "").strip()
    if not path:
        return ""
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return KUFAR_IMG_GALLERY + path.lstrip("/")


def kufar_gallery_from_html(html: str) -> list:
    """Запасной вариант: готовые URL из gallery.images на странице."""
    match = re.search(r'"gallery"\s*:\s*\{\s*"images"\s*:\s*(\[[^\]]+\])', html)
    if not match:
        return []
    try:
        items = json.loads(match.group(1))
    except (ValueError, TypeError):
        return []
    out = []
    seen = set()
    for item in items:
        if not isinstance(item, str) or not item.startswith("http"):
            continue
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def kufar_image_urls(images: list, html: str = None) -> list:
    urls = []
    seen = set()
    for img in images or []:
        path = (img or {}).get("path")
        if not path:
            continue
        url = kufar_image_url(path)
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    if html:
        for url in kufar_gallery_from_html(html):
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def kufar_to_listing(ad: dict, url: str) -> dict:
    params = ad.get("ad_parameters") or []
    brand = _param_label(params, "cars_brand_v2") or _param_label(params, "cars_brand")
    model = _param_label(params, "cars_model_v2") or _param_label(params, "cars_model")
    generation = _param_label(params, "cars_gen_v2") or _param_label(params, "cars_generation")

    if not brand and ad.get("subject"):
        parts = str(ad["subject"]).split()
        if parts:
            brand = parts[0]

    year_raw = _param(params, "regdate")
    year = None
    if year_raw and year_raw.get("v") not in (None, ""):
        try:
            year = int(str(year_raw["v"])[:4])
        except ValueError:
            pass

    mileage_raw = _param(params, "mileage")
    mileage = None
    if mileage_raw and mileage_raw.get("v") not in (None, ""):
        try:
            mileage = int(mileage_raw["v"])
        except (TypeError, ValueError):
            pass

    engine_type = _map_text(_param_label(params, "cars_engine"), ENGINE_MAP)
    gearbox_raw = _param_label(params, "cars_autogearbox") or _param_label(params, "cars_gearbox")
    gearbox = _map_text(gearbox_raw, GEARBOX_MAP)
    body = _map_text(_param_label(params, "cars_type"), BODY_MAP)
    drive = _map_text(_param_label(params, "cars_drive"), DRIVE_MAP)
    color = (_param_label(params, "cars_color") or "").lower().replace("ё", "е")
    if color and "черн" in color:
        color = "черный"
    elif color and "сер" in color:
        color = "серый"

    volume = _parse_engine_volume(_param_label(params, "cars_capacity"))
    power = None
    mod = _param_label(params, "cars_power") or ""
    match = re.search(r"(\d+)\s*л", mod.lower())
    if match:
        try:
            power = int(match.group(1))
        except ValueError:
            pass

    price_byn = _money_minor(ad.get("price_byn"))
    price_usd = _money_minor(ad.get("price_usd"))
    negotiable = not price_usd and not price_byn

    description = (ad.get("body") or ad.get("body_short") or "").strip()
    canonical = (ad.get("ad_link") or url).split("?")[0]
    subject = (ad.get("subject") or "").strip()

    if not brand or not model:
        title_bits = subject.split() if subject else []
        if title_bits and not brand:
            brand = title_bits[0]
        if len(title_bits) > 1 and not model:
            model = " ".join(title_bits[1:4])

    region = _param_label(params, "region")
    area = _param_label(params, "area")
    location = ", ".join(part for part in (area, region) if part)

    return {
        "url": canonical,
        "error": None if brand and model else "не удалось определить марку и модель",
        "source": "kufar",
        "price_negotiable": negotiable,
        "title": subject or None,
        "brand": brand or None,
        "model": model or None,
        "generation": generation or None,
        "year": year,
        "engine_volume": volume,
        "engine_type": engine_type,
        "power_hp": power,
        "gearbox": gearbox,
        "drive": drive,
        "body": body,
        "color": color or None,
        "fuel_consumption": None,
        "mileage": mileage,
        "price_byn": price_byn,
        "price_usd": price_usd,
        "market_price_usd": None,
        "description": description,
        "photos": [],
        "location": location or None,
        "currency": (ad.get("currency") or "").upper() or None,
    }


def parse_kufar_html(html: str, url: str) -> dict:
    listing_id = kufar_id_from_url(url)
    if not listing_id:
        return {"url": url, "source": "kufar", "error": "неверная ссылка Kufar"}

    ad = extract_kufar_ad(html, listing_id)
    if not ad:
        return {
            "url": url,
            "source": "kufar",
            "error": "не найдены данные объявления в HTML (возможно, страница ещё грузится)",
        }

    data = kufar_to_listing(ad, url)
    data["photos"] = kufar_image_urls(ad.get("images"), html)
    if not data.get("error") and data.get("price_usd") is None and data.get("price_byn"):
        return data  # конвертацию BYN→USD сделает вызывающий код с get_usd_rate()
    return data