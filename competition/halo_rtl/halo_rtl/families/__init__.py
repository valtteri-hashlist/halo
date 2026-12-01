"""Registry of all 6 clean-room parameterized RTL hardware families."""

from __future__ import annotations

from types import ModuleType

from . import crc_engine, dsp_pipe, protocol_fsm, rr_arbiter, skid_pipe, sync_fifo

ALL_FAMILIES: dict[str, ModuleType] = {
    sync_fifo.FAMILY_NAME: sync_fifo,
    skid_pipe.FAMILY_NAME: skid_pipe,
    rr_arbiter.FAMILY_NAME: rr_arbiter,
    crc_engine.FAMILY_NAME: crc_engine,
    protocol_fsm.FAMILY_NAME: protocol_fsm,
    dsp_pipe.FAMILY_NAME: dsp_pipe,
}

IN_DIST_FAMILIES: tuple[str, ...] = (
    sync_fifo.FAMILY_NAME,
    skid_pipe.FAMILY_NAME,
    rr_arbiter.FAMILY_NAME,
    crc_engine.FAMILY_NAME,
    protocol_fsm.FAMILY_NAME,
)

OOD_HELD_OUT_FAMILIES: tuple[str, ...] = (dsp_pipe.FAMILY_NAME,)
