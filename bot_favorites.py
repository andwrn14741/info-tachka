# -*- coding: utf-8 -*-
"""Избранные объявления по chat_id (файл JSON)."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from typing import Callable, Optional

_lock = threading.Lock()


def listing_uid(source: str, advert_id: str) -> str:
    return f"{source}:{advert_id}"


def _load(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def favorites_for_chat(path: str, chat_id) -> list:
    with _lock:
        store = _load(path)
    key = str(chat_id)
    items = store.get(key) or []
    return items if isinstance(items, list) else []


def favorite_get(path: str, chat_id, uid: str) -> Optional[dict]:
    for item in favorites_for_chat(path, chat_id):
        if item.get("uid") == uid:
            return item
    return None


def favorite_has(path: str, chat_id, uid: str) -> bool:
    return favorite_get(path, chat_id, uid) is not None


def favorite_add(path: str, chat_id, entry: dict) -> bool:
    uid = entry.get("uid")
    if not uid:
        return False
    key = str(chat_id)
    with _lock:
        store = _load(path)
        items = list(store.get(key) or [])
        items = [item for item in items if item.get("uid") != uid]
        entry = dict(entry)
        entry.setdefault("saved_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        items.insert(0, entry)
        store[key] = items[:50]
        _save(path, store)
    return True


def favorite_remove(path: str, chat_id, uid: str) -> bool:
    key = str(chat_id)
    with _lock:
        store = _load(path)
        items = list(store.get(key) or [])
        new_items = [item for item in items if item.get("uid") != uid]
        if len(new_items) == len(items):
            return False
        store[key] = new_items
        _save(path, store)
    return True