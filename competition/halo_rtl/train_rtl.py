#!/usr/bin/env python
"""Halo Environmental GRPO / Causal Env-SDPG entry point with the ``halo_rtl`` environment registered."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_RTL_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _RTL_ROOT.parent.parent
for _path in (str(_REPO_ROOT), str(_RTL_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import halo_rtl  # noqa: E402, F401 - registers "halo_rtl" in Halo's environment registry


def main() -> None:
    env_script = _REPO_ROOT / "scripts" / "training" / "grpo" / "environmental.py"
    spec = importlib.util.spec_from_file_location("_halo_environmental_entry", env_script)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Halo environmental GRPO entry point (grpo.environmental)")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.with_distributed_teardown(mod.main)()


if __name__ == "__main__":
    main()
