# -*- coding: utf-8 -*-
"""Единый logging для бота и пайплайна анализа."""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False


def setup_logging(*, verbose: bool = False) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    env = os.environ.get("BOT_LOG_LEVEL", "").strip().upper()
    if env in ("DEBUG", "INFO", "WARNING", "ERROR"):
        level = getattr(logging, env)
    else:
        level = logging.DEBUG if verbose else logging.INFO

    root = logging.getLogger("kursach")
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        root.addHandler(handler)

    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"kursach.{name}")