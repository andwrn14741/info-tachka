# -*- coding: utf-8 -*-
"""Временные папки разбора и постоянное хранение только для избранного."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from typing import Optional

_lock = threading.Lock()

INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
MAX_FOLDER_NAME = 80
REGISTRY_FILENAME = "listing_registry.json"
PROFILE_FILENAME = ".profile.json"
AD_ID_FILENAME = ".advert_id"


def _base_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def favorites_root(permanent_dir: str) -> str:
    path = os.path.join(_base_dir(), permanent_dir)
    os.makedirs(path, exist_ok=True)
    return path


def temp_root(temp_dir: str) -> str:
    path = os.path.join(_base_dir(), temp_dir)
    os.makedirs(path, exist_ok=True)
    return path


def registry_path(cache_subdir: str) -> str:
    return os.path.join(_base_dir(), cache_subdir, REGISTRY_FILENAME)


def uid_slug(uid: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", uid.strip())


def _load_registry(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_registry(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def register_listing(registry_file: str, uid: str, folder: str, tier: str) -> None:
    with _lock:
        store = _load_registry(registry_file)
        store[uid] = {
            "path": folder,
            "tier": tier,
            "updated_at": int(time.time()),
        }
        _save_registry(registry_file, store)


def remove_registry_entry(registry_file: str, uid: str) -> None:
    with _lock:
        store = _load_registry(registry_file)
        if uid in store:
            del store[uid]
            _save_registry(registry_file, store)


def get_registry_entry(registry_file: str, uid: str) -> Optional[dict]:
    return _load_registry(registry_file).get(uid)


def resolve_listing_dir(
    registry_file: str,
    uid: str,
    favorites_base: str,
    temp_base: str,
) -> Optional[str]:
    entry = get_registry_entry(registry_file, uid)
    if entry:
        path = entry.get("path")
        if path and os.path.isdir(path):
            return path
    slug = uid_slug(uid)
    for root in (temp_base, favorites_base):
        candidate = os.path.join(root, slug)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, PROFILE_FILENAME)):
            return candidate
    for root in (favorites_base, temp_base):
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            candidate = os.path.join(root, name)
            profile = os.path.join(candidate, PROFILE_FILENAME)
            if not os.path.isfile(profile):
                continue
            try:
                with open(profile, "r", encoding="utf-8") as handle:
                    profile_data = json.load(handle)
            except (OSError, ValueError):
                continue
            if profile_data.get("uid") == uid:
                return candidate
    return None


def prepare_temp_listing_dir(temp_base: str, uid: str, advert_id: str) -> str:
    path = os.path.join(temp_base, uid_slug(uid))
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, AD_ID_FILENAME), "w", encoding="utf-8") as handle:
        handle.write(str(advert_id) + "\n")
    return path


def move_listing_to_favorites(
    registry_file: str,
    uid: str,
    src_dir: str,
    dest_dir: str,
) -> str:
    os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
    if os.path.abspath(src_dir) == os.path.abspath(dest_dir):
        register_listing(registry_file, uid, dest_dir, "favorite")
        return dest_dir
    if os.path.isdir(dest_dir):
        shutil.rmtree(dest_dir, ignore_errors=True)
    shutil.move(src_dir, dest_dir)
    register_listing(registry_file, uid, dest_dir, "favorite")
    return dest_dir


def delete_listing_folder(folder: str) -> None:
    if folder and os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)


def cleanup_stale_temp(temp_base: str, registry_file: str, max_age_hours: int) -> int:
    """Удаляет временные папки старше max_age_hours. Возвращает число удалённых."""
    if max_age_hours <= 0 or not os.path.isdir(temp_base):
        return 0
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    store = _load_registry(registry_file)
    for name in list(os.listdir(temp_base)):
        folder = os.path.join(temp_base, name)
        if not os.path.isdir(folder):
            continue
        try:
            mtime = os.path.getmtime(folder)
        except OSError:
            continue
        if mtime > cutoff:
            continue
        tier = None
        for uid, entry in list(store.items()):
            if os.path.abspath(entry.get("path") or "") == os.path.abspath(folder):
                tier = entry.get("tier")
                if tier == "favorite":
                    break
                del store[uid]
        if tier == "favorite":
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed += 1
    _save_registry(registry_file, store)
    return removed