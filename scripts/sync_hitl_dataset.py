# -*- coding: utf-8 -*-
"""Сборка HITL-датасета из manual + масок подкрепления."""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rust_hitl_core import sync_hitl_dataset

if __name__ == "__main__":
    print(sync_hitl_dataset())