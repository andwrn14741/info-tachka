# -*- coding: utf-8 -*-
"""ID сообщений Telegram для карточки объявления (заголовок / блок с кнопками)."""

from __future__ import annotations

import json
import os
import threading

_lock = threading.Lock()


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


def save_listing_msg_ids(
    path: str,
    chat_id,
    uid: str,
    header_id: int,
    footer_id: int,
    *,
    extra_ids: list[int] | None = None,
) -> None:
    key = str(chat_id)
    with _lock:
        store = _load(path)
        per_chat = dict(store.get(key) or {})
        per_chat[uid] = {
            "header": header_id,
            "footer": footer_id,
            "verdict": footer_id,
            "extra": list(extra_ids or []),
        }
        store[key] = per_chat
        _save(path, store)


def get_listing_msg_ids(path: str, chat_id, uid: str) -> dict:
    return dict((_load(path).get(str(chat_id)) or {}).get(uid) or {})


def register_reply_target(path: str, chat_id, uid: str, message_id: int) -> None:
    """Любое сообщение карточки можно процитировать вопросом → uid объявления."""
    key = str(chat_id)
    mid = str(message_id)
    with _lock:
        store = _load(path)
        per_chat = dict(store.get(key) or {})
        rev = dict(per_chat.get("_by_msg") or {})
        rev[mid] = uid
        per_chat["_by_msg"] = rev
        store[key] = per_chat
        _save(path, store)


def uid_for_message(path: str, chat_id, message_id: int) -> Optional[str]:
    key = str(chat_id)
    mid = str(message_id)
    per_chat = (_load(path).get(key) or {})
    rev = per_chat.get("_by_msg") or {}
    if mid in rev:
        return rev[mid]
    uid_map = {k: v for k, v in per_chat.items() if k != "_by_msg"}
    for uid, ids in uid_map.items():
        if not isinstance(ids, dict):
            continue
        if message_id in (ids.get("header"), ids.get("footer"), ids.get("verdict")):
            return uid
        extra = ids.get("extra") or []
        if message_id in extra:
            return uid
    return None