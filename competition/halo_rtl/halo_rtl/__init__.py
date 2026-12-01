"""Halo RTL: Clean-Room Multi-Turn Hardware Design & Verification RL Environment (Apache-2.0)."""

from .environment import (
    DEFAULT_SYSTEM_PROMPT,
    RTL_TOOLS_OPENAI_SCHEMA,
    HaloRTLEnvironment,
    RTLEpisodeWorkspace,
    register_halo_rtl_environment,
)
from .verifier import VerificationReport, format_sdpg_feedback, resolve_eda_tools, verify_rtl

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "HaloRTLEnvironment",
    "RTLEpisodeWorkspace",
    "RTL_TOOLS_OPENAI_SCHEMA",
    "VerificationReport",
    "format_sdpg_feedback",
    "register_halo_rtl_environment",
    "resolve_eda_tools",
    "verify_rtl",
]
