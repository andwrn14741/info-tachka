# -*- coding: utf-8 -*-
"""Согласование имён переменных .env с OpenAI-совместимым API (OpenRouter)."""

from __future__ import annotations

import os

OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"


def _first_env(*names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def apply_llm_env_aliases() -> dict[str, str]:
    """
    Подставляет DAMAGE_LLM_* из llm_api / llm и типичных алиасов.
    Не перезаписывает уже заданные DAMAGE_LLM_*.
    """
    applied: dict[str, str] = {}

    if not _first_env("DAMAGE_LLM_API_KEY"):
        key = _first_env(
            "llm_api",
            "LLM_API",
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
        )
        if key:
            os.environ["DAMAGE_LLM_API_KEY"] = key
            applied["DAMAGE_LLM_API_KEY"] = "alias"

    if not _first_env("DAMAGE_LLM_MODEL"):
        model = _first_env("llm", "LLM_MODEL", "LLM")
        if model:
            os.environ["DAMAGE_LLM_MODEL"] = model
            applied["DAMAGE_LLM_MODEL"] = model

    if not _first_env("DAMAGE_LLM_BASE_URL"):
        base = _first_env(
            "DAMAGE_LLM_BASE_URL",
            "llm_base_url",
            "LLM_BASE_URL",
            "OPENROUTER_BASE_URL",
        )
        if not base:
            key = _first_env("DAMAGE_LLM_API_KEY")
            if key.startswith("sk-or-"):
                base = OPENROUTER_DEFAULT_BASE
        if base:
            os.environ["DAMAGE_LLM_BASE_URL"] = base.rstrip("/")
            applied["DAMAGE_LLM_BASE_URL"] = os.environ["DAMAGE_LLM_BASE_URL"]

    return applied