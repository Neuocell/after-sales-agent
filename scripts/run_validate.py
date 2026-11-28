#!/usr/bin/env python3
"""Validate eval/train datasets against schema, split rules, and env gold consistency."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.validate_dataset import main

if __name__ == "__main__":
    raise SystemExit(main())
