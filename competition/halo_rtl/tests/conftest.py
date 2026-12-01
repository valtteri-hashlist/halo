"""Ensure ``halo_rtl`` is importable when pytest is invoked from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

_RTL_ROOT = str(Path(__file__).resolve().parent.parent)
if _RTL_ROOT not in sys.path:
    sys.path.insert(0, _RTL_ROOT)
