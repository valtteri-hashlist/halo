# SPDX-License-Identifier: Apache-2.0
"""Targeted +100-150 hard-curriculum clean-room RTL expansion across 5 disjoint families.

Targets multi-state FSM handshakes, streaming datapath framing, reset/power-corner
sequencing, DMA descriptor engines, and multi-channel bus bridges without touching
any eval (`sync_fifo`, `skid_pipe`, `rr_arbiter`, `crc_engine`, `protocol_fsm`),
OOD (`dsp_pipe`), or prior 8 training families (`synth_train_hard.jsonl`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expand_blueprints as exp_bp  # noqa: E402
import synth_rtl_tasks as base_synth  # noqa: E402
from dedup_audit import audit_contamination, load_jsonl  # noqa: E402
from halo_rtl.verifier import resolve_eda_tools  # noqa: E402

CURRICULUM_V2_BLUEPRINTS: list[base_synth.Blueprint] = [
    # --- stream_framer (9 blueprints) ---
    base_synth.Blueprint(
        module_name="axis_mtu_chunk_splitter",
        family="stream_framer",
        title="AXI-Stream Fixed-MTU Multi-Beat Packet Splitter",
        difficulty="hard",
        summary="Splits long incoming 32-bit AXI-Stream packets into sub-frames of at most max_beats (tlast asserted every max_beats beats or on input s_tlast) while preserving full valid/ready backpressure.",
        requirements=[
            "Ports: clk, rst, max_beats[4:0], s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out reg), m_tready, m_tdata(out reg [31:0]), m_tlast(out reg), subframes_done(out reg [15:0]).",
            "Register slice output stage: s_tready = !m_tvalid || m_tready; never drop or duplicate beats on backpressure.",
            "Reset clears output valid/last/counter cleanly; a single-beat packet resets beat counter to 0.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_tkeep_byte_compactor",
        family="stream_framer",
        title="AXI-Stream 4-Byte Sparse-tkeep Compactor & Gearbox",
        difficulty="hard",
        summary="Accepts 32-bit sparse AXI-Stream beats with arbitrary 4-bit s_tkeep masks and packs contiguous valid bytes into packed 32-bit m_tdata beats, flushing partial trailing bytes on s_tlast.",
        requirements=[
            "Ports: clk, rst, s_tvalid, s_tready(out wire), s_tdata[31:0], s_tkeep[3:0], s_tlast, m_tvalid(out reg), m_tready, m_tdata(out reg [31:0]), m_tkeep(out reg [3:0]), m_tlast(out reg).",
            "Handle consecutive back-to-back s_tlast packets cleanly without losing buffered remainder bytes.",
            "On s_tlast with 0 buffered bytes and s_tkeep==0, emit a 1-beat tlast flush with m_tkeep=4'b0000.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_hdr_prepend_fsm",
        family="stream_framer",
        title="AXI-Stream 2-Beat Protocol Header Prepender FSM",
        difficulty="hard",
        summary="3-state FSM (IDLE/HDR0/HDR1/PAYLOAD) injecting 64-bit {hdr_hi, hdr_lo} ahead of every incoming packet before forwarding payload beats transparently.",
        requirements=[
            "Ports: clk, rst, hdr_hi[31:0], hdr_lo[31:0], s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out wire), m_tready, m_tdata[31:0](out wire), m_tlast(out wire).",
            "Captures hdr_hi/hdr_lo only when input s_tvalid fires at start of packet; stalls s_tready=0 during HDR0 and HDR1 emission.",
            "Supports immediate back-to-back packets after m_tvalid && m_tready && m_tlast.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_hdr_stripper_fsm",
        family="stream_framer",
        title="AXI-Stream Programmable N-Beat Header Stripper & Remainder Forwarder",
        difficulty="hard",
        summary="Drops the first skip_beats beats of each packet; if a packet ends before skip_beats completes, clears state cleanly and asserts short_pkt_err pulse.",
        requirements=[
            "Ports: clk, rst, skip_beats[3:0], s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out wire), m_tready, m_tdata[31:0](out wire), m_tlast(out wire), short_pkt_err(out reg).",
            "Zero-cycle pass-through when in PAYLOAD phase with s_tready tracking m_tready; skip_beats==0 forwards all beats.",
            "Reset clears beat counter and phase cleanly; short_pkt_err pulses 1 cycle on truncated headers.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_pad_to_min_len",
        family="stream_framer",
        title="AXI-Stream Zero-Padding Minimum Frame-Length Enforcer FSM",
        difficulty="hard",
        summary="Counts accepted payload beats per packet; if s_tlast arrives before min_beats beats have been sent, withholds m_tlast and emits zero-padded beats until min_beats is met.",
        requirements=[
            "Ports: clk, rst, min_beats[5:0], s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out wire), m_tready, m_tdata[31:0](out wire), m_tlast(out wire).",
            "During PAD phase, s_tready=0, m_tvalid=1, m_tdata=32'd0, and m_tlast=1 only on the final pad beat.",
            "Never corrupts payload beats or stalls forever if min_beats <= actual beats.",
        ],
    ),
    base_synth.Blueprint(
        module_name="stream_rle_encoder_fsm",
        family="stream_framer",
        title="8-Bit Run-Length Stream Encoder with Valid/Ready Flush FSM",
        difficulty="hard",
        summary="Compresses consecutive identical 8-bit symbols into (count[7:0], symbol[7:0]) pairs up to run max 255, flushing immediately on symbol change, max run, or s_last.",
        requirements=[
            "Ports: clk, rst, s_valid, s_last, s_data[7:0], s_ready(out wire), m_valid(out reg), m_ready, m_count[7:0](out reg), m_symbol[7:0](out reg), m_last(out reg).",
            "Uses multi-state RUN/EMIT/FLUSH FSM so symbol changes when m_valid && !m_ready never overwrite the active run.",
        ],
    ),
    base_synth.Blueprint(
        module_name="stream_rle_decoder_fsm",
        family="stream_framer",
        title="8-Bit Run-Length Stream Expander FSM with Backpressure Hold",
        difficulty="hard",
        summary="Expands input tokens (s_count[7:0], s_symbol[7:0], s_last) into s_count consecutive valid/ready output beats, holding m_last high only on the very last expanded beat when s_last==1.",
        requirements=[
            "Ports: clk, rst, s_valid, s_count[7:0], s_symbol[7:0], s_last, s_ready(out wire), m_valid(out wire), m_ready, m_data[7:0](out wire), m_last(out wire).",
            "If s_count==0, consumes and discards the token cleanly in 1 cycle without emitting spurious beats.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_dual_channel_interleaver",
        family="stream_framer",
        title="2-Channel Word-Interleaving AXI-Stream Packet Combiner FSM",
        difficulty="hard",
        summary="Locks onto channel 0 or channel 1 packet-by-packet until m_tlast handshake completes (never mid-packet interleaving), tracking a 1-bit ch_id tag.",
        requirements=[
            "Ports: clk, rst, s0_tvalid, s0_tready(out wire), s0_tdata[15:0], s0_tlast, s1_tvalid, s1_tready(out wire), s1_tdata[15:0], s1_tlast, m_tvalid(out wire), m_tready, m_tdata[15:0](out wire), m_tlast(out wire), m_ch(out wire).",
            "Alternates priority pointer only after m_tvalid && m_tready && m_tlast completes, guaranteeing atomic frame forwarding.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_flush_abort_gate",
        family="stream_framer",
        title="AXI-Stream Mid-Packet Abort & Safe Frame-Boundary Drain FSM",
        difficulty="hard",
        summary="Forwards packets cleanly, or on abort_req truncates an active packet safely by asserting m_tlast immediately on the next transferred beat and draining remaining input beats up to s_tlast.",
        requirements=[
            "Ports: clk, rst, abort_req, s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out wire), m_tready, m_tdata[31:0](out wire), m_tlast(out wire), m_aborted(out wire), draining(out wire).",
            "Never hangs downstream protocol (every started m_tvalid packet always terminates with m_tlast before accepting next frame).",
        ],
    ),
    # --- handshake_xbar (9 blueprints) ---
    base_synth.Blueprint(
        module_name="vr_join_sync_2to1",
        family="handshake_xbar",
        title="2-to-1 Valid/Ready Join Synchronizer with Atomic Stalling",
        difficulty="hard",
        summary="Presents combined {b_data, a_data} downstream only when BOTH a_valid and b_valid are high, holding both upstream sources stalled until out_ready acknowledges.",
        requirements=[
            "Ports: clk, rst, a_valid, a_data[15:0], a_ready(out wire), b_valid, b_data[15:0], b_ready(out wire), out_valid(out wire), out_data[31:0](out wire), out_ready.",
            "Zero combinational loops: a_ready = a_valid && b_valid && out_ready; b_ready = a_valid && b_valid && out_ready (or registered skid buffer).",
            "Tracks paired transfer count out_count[15:0] (out reg) incrementing strictly on synchronous handshake.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_fork_2way_lockstep",
        family="handshake_xbar",
        title="1-to-2 Valid/Ready Broadcast Fork with Per-Branch Done Tracking",
        difficulty="hard",
        summary="Broadcasts single upstream item to two independent downstream consumers A and B at different speeds, retiring upstream s_ready only once both branches accept.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[31:0], s_ready(out wire), a_valid(out wire), a_data[31:0](out wire), a_ready, b_valid(out wire), b_data[31:0](out wire), b_ready.",
            "Maintains done_a and done_b registers so fast consumer never receives duplicate copy while slow consumer stalls.",
            "Reset clears done_a/done_b cleanly even if upstream stalls mid-fork.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_commit_abort_buffer",
        family="handshake_xbar",
        title="Speculative 4-Beat Valid/Commit/Rollback Queue FSM",
        difficulty="hard",
        summary="Buffers up to 4 speculative incoming beats without exposing them downstream; commit_pulse releases stored beats in order while rollback_pulse discards all uncommitted beats.",
        requirements=[
            "Ports: clk, rst, in_valid, in_data[15:0], in_ready(out wire), commit_pulse, rollback_pulse, out_valid(out wire), out_data[15:0](out wire), out_ready, busy_drain(out wire).",
            "During DRAIN phase after commit_pulse, stalls new speculative writes until all committed beats drain out.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_ordered_resp_collector",
        family="handshake_xbar",
        title="2-Way Out-of-Order Tag Reorder & In-Order Release Collector FSM",
        difficulty="hard",
        summary="Dispatches requests sequentially with 2-bit seq_tag (0..3) and buffers out-of-order responses from downstream so responses always emerge in exact dispatch order.",
        requirements=[
            "Ports: clk, rst, req_valid, req_tag(out reg [1:0]), req_ready, resp_valid, resp_tag[1:0], resp_data[15:0], resp_ready(out wire), out_valid(out wire), out_data[15:0](out wire), out_ready.",
            "Tracks up to 4 in-flight tags in a 4-slot scoreboard (issued, resp_rcvd, data) with head/tail wrap-around pointers.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_timeout_watchdog_bridge",
        family="handshake_xbar",
        title="Valid/Ready Watchdog Bridge with Stalled-Transaction Fault Drain",
        difficulty="hard",
        summary="Forwards upstream requests downstream; if downstream m_ready stays 0 for > timeout_limit cycles while m_valid==1, aborts pending wait, drops stalled beat, and raises fault_irq.",
        requirements=[
            "Ports: clk, rst, timeout_limit[7:0], s_valid, s_data[31:0], s_ready(out wire), m_valid(out reg), m_data[31:0](out reg), m_ready, timeout_fault(out reg), fault_count(out reg [7:0]).",
            "Resets stall timer immediately when m_ready==1 or !m_valid.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_barrier_sync_3port",
        family="handshake_xbar",
        title="3-Master Hardware Barrier Rendezvous & Release FSM",
        difficulty="hard",
        summary="Waits until all 3 independent valid/ack agents arrive at barrier (req[2:0], may assert on different cycles), then pulses release[2:0] simultaneously until each acks.",
        requirements=[
            "Ports: clk, rst, arrive[2:0], ack[2:0], ready_wait[2:0](out reg), release_go[2:0](out reg), barrier_epoch(out reg [7:0]).",
            "Handles staggered arrivals and staggered release acknowledgements without missing next-epoch arrivals.",
        ],
    ),
    base_synth.Blueprint(
        module_name="valid_pulse_to_vr_elastic",
        family="handshake_xbar",
        title="Non-Blocking Valid-Only Producer to Backpressured Valid/Ready Adapter",
        difficulty="hard",
        summary="Captures zero-ready valid-only producer pulses into an 8-deep elastic store, forwarding downstream with full valid/ready and saturating drop_cnt on overflow.",
        requirements=[
            "Ports: clk, rst, pulse_valid, pulse_data[15:0], out_valid(out wire), out_data[15:0](out wire), out_ready, overflow_drop(out reg), drop_cnt(out reg [7:0]), fill_lvl(out wire [3:0]).",
            "Simultaneous push and pop when nearly full must succeed cleanly with zero false overflow.",
        ],
    ),
    base_synth.Blueprint(
        module_name="credit_ring_node_fsm",
        family="handshake_xbar",
        title="Single-Channel Credit-Based Flow-Control Transmitter & Credit Accumulator",
        difficulty="hard",
        summary="Initializes downstream credits to init_credits, decrements by 1 per transmitted valid flit, increments on credit_ret_pulse, and handles simultaneous tx+credit_ret without off-by-one drift.",
        requirements=[
            "Ports: clk, rst, init_credits[4:0], s_valid, s_data[31:0], s_ready(out wire), credit_ret_pulse, tx_valid(out reg), tx_data[31:0](out reg), credits_avail(out reg [4:0]), credit_underflow_err(out reg).",
            "Zero flits emitted when credits_avail==0 unless credit_ret_pulse arrives or credits>0 after accounting.",
        ],
    ),
    base_synth.Blueprint(
        module_name="vr_demux_1to4_route_fsm",
        family="handshake_xbar",
        title="1-to-4 Route-Checked Valid/Ready Demux with Sticky Error Drain",
        difficulty="hard",
        summary="Routes incoming packet beats {dest[1:0], data} to one of 4 output channels locked per frame until s_last; invalid/disabled port mask drops packet and asserts drop_err.",
        requirements=[
            "Ports: clk, rst, port_en[3:0], s_valid, s_dest[1:0], s_data[15:0], s_last, s_ready(out wire), m_valid[3:0](out wire), m_data[15:0](out wire), m_last(out wire), m_ready[3:0], drop_err(out reg).",
            "Captures route lock at first beat of packet so s_dest changes mid-packet cannot split a frame.",
        ],
    ),
    # --- reset_power_ctrl (8 blueprints) ---
    base_synth.Blueprint(
        module_name="pwr_rail_3stage_seq_fsm",
        family="reset_power_ctrl",
        title="3-Rail Power-Up / Power-Down Sequencer with Fault Rollback FSM",
        difficulty="hard",
        summary="Sequences 3 power rails (en_core -> en_io -> en_pll) waiting for pgood[2:0] with per-stage timeout; if any rail fails pgood before timeout or drops mid-run, executes reverse power-down rollback.",
        requirements=[
            "Ports: clk, rst, pwr_req, pgood[2:0], stage_timeout[7:0], rail_en[2:0](out reg), iso_n(out reg), rst_release_n(out reg), pwr_ready(out reg), fault_latch(out reg).",
            "Strict reverse order teardown on !pwr_req or fault: rst_release_n=0 -> iso_n=0 -> rail_en[2]=0 -> rail_en[1]=0 -> rail_en[0]=0.",
        ],
    ),
    base_synth.Blueprint(
        module_name="qchannel_lpi_ctrl_fsm",
        family="reset_power_ctrl",
        title="ARM Q-Channel Low-Power Clock/Power Gating Handshake FSM",
        difficulty="hard",
        summary="Implements 4-phase Q-channel protocol (qreqn, qacceptn, qdeny) controlling downstream idle gate and bus drain before safely dropping clk_en.",
        requirements=[
            "Ports: clk, rst, sleep_req, dev_busy, qactive_hint, qreqn(out reg), qacceptn_in, qdeny_in, clk_en(out reg), q_state[2:0](out reg).",
            "Strictly follows Q_RUN -> Q_REQUEST -> (Q_STOPPED | Q_DENIED -> Q_CONTINUE -> Q_RUN) transitions with zero glitches.",
        ],
    ),
    base_synth.Blueprint(
        module_name="reset_domain_drain_fsm",
        family="reset_power_ctrl",
        title="Safe Subsystem Reset Controller with Outstanding-Transaction Drain",
        difficulty="hard",
        summary="On sw_rst_req, first blocks new requests (gate_new_req=1), tracks outstanding_cnt until 0 (or drain_timeout expires), asserts domain_rst=1 for hold_cycles, then releases cleanly.",
        requirements=[
            "Ports: clk, rst, sw_rst_req, req_fire, rsp_fire, drain_timeout[7:0], hold_cycles[3:0], gate_new_req(out reg), domain_rst(out reg), forced_abort(out reg), rst_busy(out wire).",
            "Never stalls in DRAIN when req_fire==0 && outstanding_cnt==0; handles simultaneous req+rsp cleanly.",
        ],
    ),
    base_synth.Blueprint(
        module_name="retention_save_restore_fsm",
        family="reset_power_ctrl",
        title="Retention Sleep/Wake Save-Isolate-Restore Power FSM",
        difficulty="hard",
        summary="Sequences entry into retention sleep (halt -> save_pulse -> isolate -> pwr_off) and wake restore (pwr_on -> restore_pulse -> unisolate -> resume) driven by sleep_en.",
        requirements=[
            "Ports: clk, rst, sleep_en, bus_idle, ack_pwr, save_pulse(out reg), restore_pulse(out reg), iso_en(out reg), ret_latch_en(out reg), pwr_switch_en(out reg), awake(out wire).",
            "Each step enforces minimum 2-cycle settle delay before advancing state; wake cannot start while sleep sequence still active.",
        ],
    ),
    base_synth.Blueprint(
        module_name="brownout_hysteresis_fsm",
        family="reset_power_ctrl",
        title="Supply Brownout Monitor with Dual-Threshold Hysteresis & Debounce Reset",
        difficulty="hard",
        summary="Monitors 8-bit ADC vdd_meas against low_thresh and high_thresh; trips reset_out after bad_cnt consecutive low samples and only releases after good_cnt consecutive samples >= high_thresh.",
        requirements=[
            "Ports: clk, rst, sample_en, vdd_meas[7:0], low_thresh[7:0], high_thresh[7:0], bad_limit[3:0], good_limit[3:0], reset_out(out reg), brownout_event_cnt(out reg [7:0]).",
            "On power-on reset, reset_out starts asserted (=1) until vdd_meas qualifies good_limit consecutive cycles.",
        ],
    ),
    base_synth.Blueprint(
        module_name="watchdog_cooldown_rst_fsm",
        family="reset_power_ctrl",
        title="Windowed Watchdog with Escalating Soft-to-Hard Reset Cooldown FSM",
        difficulty="hard",
        summary="Fires soft_rst on first watchdog expiry; if host fails to kick within post_boot_grace cycles after soft_rst, escalates to hard_rst cooldown before retry.",
        requirements=[
            "Ports: clk, rst, kick, wdt_en, kick_period[7:0], cooldown_cycles[5:0], soft_rst(out reg), hard_rst(out reg), rst_cause[1:0](out reg), trip_cnt(out reg [3:0]).",
            "Resets kick timer cleanly on valid kick; clears escalation state after clean kick.",
        ],
    ),
    base_synth.Blueprint(
        module_name="warm_cold_ram_scrub_fsm",
        family="reset_power_ctrl",
        title="Power-On Memory Zero-Scrub & Reset-Hold Release FSM",
        difficulty="hard",
        summary="Holds sys_rst_n=0 after power-on or cold_rst_req while sequentially scrubbing 32 memory addresses 0..31 to zero, optionally skipping scrub on warm_rst_req.",
        requirements=[
            "Ports: clk, rst, warm_rst_req, cold_rst_req, mem_wr_en(out reg), mem_addr[4:0](out reg), mem_wdata[31:0](out reg), sys_rst_n(out reg), scrub_done(out reg).",
            "cold_rst_req interrupts any idle/warm path cleanly to scrub all 32 addresses 0..31 before asserting sys_rst_n=1.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dual_clk_enable_glitchless_fsm",
        family="reset_power_ctrl",
        title="2-Source Safe Clock-Mux & Reset-Aware Enable Handshake FSM",
        difficulty="hard",
        summary="Transitions sel_ack smoothly from clock 0 enable to clock 1 enable using break-before-make idle hold cycles and synchronous reset recovery to default clk 0.",
        requirements=[
            "Ports: clk, rst, sel_req, dead_cycles[3:0], en_clk0(out reg), en_clk1(out reg), sel_active(out reg), switching(out wire).",
            "Strictly guarantees !(en_clk0 && en_clk1) on every clock edge including the cycle sel_req toggles mid-transition.",
        ],
    ),
    # --- dma_desc_engine (8 blueprints) ---
    base_synth.Blueprint(
        module_name="dma_2d_stride_addr_fsm",
        family="dma_desc_engine",
        title="2D Strided Block-DMA Address Generator with Valid/Ready FSM",
        difficulty="hard",
        summary="Generates X*Y element addresses starting from base_addr stepping by +elem_stride across row_len elements, then advancing row base by +line_stride.",
        requirements=[
            "Ports: clk, rst, start, base_addr[31:0], elem_stride[15:0], line_stride[15:0], row_len[7:0], num_rows[7:0], cmd_valid(out wire), cmd_ready, cmd_addr[31:0](out reg), cmd_last(out wire), busy(out wire), done_pulse(out reg).",
            "cmd_last asserts solely on the final (row==num_rows-1, col==row_len-1) beat; supports start with row_len==0/num_rows==0 gracefully.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_4kb_boundary_chunker",
        family="dma_desc_engine",
        title="AXI4 4KB Address-Boundary Burst Splitter FSM",
        difficulty="hard",
        summary="Splits arbitrary (addr[31:0], byte_len[15:0]) DMA transfer into sequential 4-byte-beat bursts that never cross a 4096-byte (addr[11:0]) boundary and respect max 16-beat limit.",
        requirements=[
            "Ports: clk, rst, in_valid, in_addr[31:0], in_len_bytes[15:0], in_ready(out wire), out_valid(out wire), out_addr[31:0](out reg), out_beats[4:0](out wire), out_last(out wire), out_ready.",
            "Computes max safe beats before 4KB boundary on each chunk cleanly without crossing 0x1000 alignment.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_desc_ring_doorbell_fsm",
        family="dma_desc_engine",
        title="Circular Descriptor-Ring Head/Tail Doorbell & Wrap-Around FSM",
        difficulty="hard",
        summary="Maintains ring head/tail pointers over 16-entry descriptor ring, fetches pending slots up to tail_ptr, stalls cleanly when ring empty, and raises irq on wrap or eop.",
        requirements=[
            "Ports: clk, rst, doorbell_wr, new_tail[3:0], fetch_ready, desc_done, desc_eop, fetch_valid(out wire), fetch_idx[3:0](out wire), head_ptr(out reg [3:0]), pending_cnt(out wire [4:0]), irq_pulse(out reg).",
            "Properly distinguishes empty (head==tail) vs full using explicit count/wrap bit.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_sg_ll_prefetch_fsm",
        family="dma_desc_engine",
        title="Linked-List Scatter-Gather Descriptor Fetch & Execute Sequencer FSM",
        difficulty="hard",
        summary="Reads descriptor words (addr, len, next_ptr, flags[stop,irq]) over memory-read handshake, issues beat commands for len beats, then either follows next_ptr or halts.",
        requirements=[
            "Ports: clk, rst, start, start_ptr[15:0], rd_req_valid(out wire), rd_req_addr[15:0](out wire), rd_req_ready, rd_rsp_valid, rd_rsp_addr[31:0], rd_rsp_len[7:0], rd_rsp_next[15:0], rd_rsp_flags[1:0], beat_valid(out wire), beat_addr[31:0](out wire), beat_ready, done_irq(out reg).",
            "Flags: bit0=stop_after_desc, bit1=irq_on_done.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_irq_coalesce_fsm",
        family="dma_desc_engine",
        title="Interrupt Coalescing & Dual Count/Timer Threshold FSM",
        difficulty="hard",
        summary="Coalesces completion pulses until either completed_cnt >= max_count OR age_timer >= max_wait_cycles, asserting irq_out until host ack_clr resets counters.",
        requirements=[
            "Ports: clk, rst, comp_pulse, max_count[7:0], max_wait[11:0], ack_clr, irq_out(out reg), batch_cnt(out reg [7:0]).",
            "Age timer starts counting only on first unacknowledged comp_pulse; simultaneous comp_pulse and ack_clr preserves the new pulse cleanly.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_pingpong_buf_ctrl",
        family="dma_desc_engine",
        title="Double-Buffered Ping-Pong DMA Producer/Consumer Lock FSM",
        difficulty="hard",
        summary="Tracks ownership state (FREE, PRODUCER_FILL, READY_READ, CONSUMER_DRAIN) for buffers 0 and 1 independently so producer and consumer run concurrently without tearing.",
        requirements=[
            "Ports: clk, rst, prod_req, prod_done, cons_req, cons_done, prod_grant(out reg), prod_buf(out reg), cons_grant(out reg), cons_buf(out reg), buf_full[1:0](out wire).",
            "Strictly preserves FIFO order across ping/pong flips when both buffers become full.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_write_combine_acc",
        family="dma_desc_engine",
        title="8-Bit Byte-Write Coalescer to 32-Bit Aligned Bus Master FSM",
        difficulty="hard",
        summary="Accumulates sequential/sparse 8-bit writes targeting the same 32-bit word address into {wstrb[3:0], wdata[31:0]} and flushes on word boundary change, flush_req, or full wstrb==4'b1111.",
        requirements=[
            "Ports: clk, rst, in_valid, in_addr[15:0], in_byte[7:0], in_ready(out wire), flush_req, out_valid(out wire), out_waddr[13:0](out wire), out_wdata[31:0](out wire), out_wstrb[3:0](out wire), out_ready.",
            "Same-word merges bitwise OR into active word without stalling until flush condition.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dma_err_rollback_drain",
        family="dma_desc_engine",
        title="DMA In-Flight Beat Counter & Bus-Error Clean Drain FSM",
        difficulty="hard",
        summary="Tracks up to 16 issued write beats awaiting bresp; on any bresp!=2'b00 error, halts new issue, drains all remaining outstanding responses to zero, then asserts err_halted until clr_err.",
        requirements=[
            "Ports: clk, rst, start_beat, clr_err, issue_valid(out wire), issue_ready, resp_valid, resp_err, outstanding[4:0](out reg), err_halted(out reg), err_cnt(out reg [3:0]).",
            "clr_err only clears err_halted after outstanding==0 so stale error responses cannot corrupt next job.",
        ],
    ),
    # --- axi_bridge_fsm (8 blueprints) ---
    base_synth.Blueprint(
        module_name="axil_to_apb4_bridge_fsm",
        family="axi_bridge_fsm",
        title="AXI4-Lite Slave to APB4 Master Protocol Bridge FSM",
        difficulty="hard",
        summary="Translates decoupled AXI4-Lite AW/W writes and AR reads into serialized APB4 SETUP/ACCESS phases with write priority over read and pslverr->rresp/bresp propagation.",
        requirements=[
            "Ports: standard 32-bit AXI4-Lite slave (aw/w/b/ar/r channels) + APB4 master (psel, penable, pwrite, paddr[15:0], pwdata[31:0], pstrb[3:0], pready, prdata[31:0], pslverr).",
            "Captures both awaddr and wdata (even if AW arrives before W or W before AW) before entering APB SETUP phase.",
            "Drives bresp/rresp = pslverr ? 2'b10 : 2'b00 accurately and returns cleanly to IDLE.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axi_upsizer_16to32_fsm",
        family="axi_bridge_fsm",
        title="16-Bit to 32-Bit Valid/Ready Stream/Beat Upsizer with Odd-Beat Flush",
        difficulty="hard",
        summary="Packs pairs of 16-bit beats (lower half first, upper half second) into 32-bit beats with 4-bit out_keep, immediately flushing partial upper-zero half on in_last.",
        requirements=[
            "Ports: clk, rst, in_valid, in_data[15:0], in_last, in_ready(out wire), out_valid(out wire), out_data[31:0](out wire), out_keep[3:0](out wire), out_last(out wire), out_ready.",
            "Sets out_keep = 4'b0011 on odd-length packet last beat, 4'b1111 on even-length beats.",
        ],
    ),
    base_synth.Blueprint(
        module_name="ahb_to_vr_burst_unwrap",
        family="axi_bridge_fsm",
        title="AHB-Lite Address/Data Pipelined Slave to Valid/Ready Stream Adapter",
        difficulty="hard",
        summary="Converts AHB-Lite pipelined htrans/hwrite/haddr/hwdata/hreadyout protocol (NONSEQ/SEQ/IDLE/BUSY) into stallable valid/ready request channel.",
        requirements=[
            "Ports: clk, rst, hsel, htrans[1:0], hwrite, haddr[15:0], hwdata[31:0], hready_in, hready_out(out wire), hresp(out wire), hrdata[31:0](out wire), cmd_valid(out wire), cmd_write(out wire), cmd_addr[15:0](out wire), cmd_wdata[31:0](out wire), cmd_ready, rsp_valid, rsp_rdata[31:0], rsp_err.",
            "Correctly handles AHB 1-cycle address-to-data phase skew on writes and holds hready_out=0 until downstream completes.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axi_posted_wr_barrier",
        family="axi_bridge_fsm",
        title="Posted-Write Absorber with Read-After-Write Coherence Barrier FSM",
        difficulty="hard",
        summary="Immediately acknowledges upstream writes into an 8-deep write queue; any upstream read stalls until all older posted writes drain and receive downstream bvalid acks.",
        requirements=[
            "Ports: clk, rst, s_wr_valid, s_wr_addr[15:0], s_wr_data[31:0], s_wr_ready(out wire), s_rd_valid, s_rd_addr[15:0], s_rd_ready(out wire), m_wr_valid(out wire), m_wr_addr[15:0](out wire), m_wr_data[31:0](out wire), m_wr_ready, m_wr_ack, m_rd_valid(out wire), m_rd_addr[15:0](out wire), m_rd_ready.",
            "Read never fires downstream while posted write queue is non-empty OR unacknowledged writes > 0.",
        ],
    ),
    base_synth.Blueprint(
        module_name="wb_classic_to_pipe_fsm",
        family="axi_bridge_fsm",
        title="Wishbone Classic Single-Cycle Master to Wishbone B4 Pipelined Adapter FSM",
        difficulty="hard",
        summary="Bridges Wishbone Classic (holds cyc/stb until ack) to Wishbone B4 pipelined (drops stb after !stall_i while holding cyc until ack_i returns).",
        requirements=[
            "Ports: clk, rst, c_cyc_i, c_stb_i, c_we_i, c_adr_i[15:0], c_dat_i[31:0], c_ack_o(out reg), c_dat_o(out reg [31:0]), p_cyc_o(out reg), p_stb_o(out reg), p_we_o(out reg), p_adr_o(out reg [15:0]), p_dat_o(out reg [31:0]), p_stall_i, p_ack_i, p_dat_i[31:0].",
            "FSM states: IDLE -> ISSUE_STB (wait !p_stall_i) -> WAIT_ACK (p_stb_o=0, wait p_ack_i) -> RESP.",
        ],
    ),
    base_synth.Blueprint(
        module_name="sram_rmw_hazard_ctrl",
        family="axi_bridge_fsm",
        title="Single-Port 1-Cycle Latency SRAM Masked-Write RMW Hazard FSM",
        difficulty="hard",
        summary="Executes full-word reads/writes in 1 cycle or sub-word byte-masked RMW (IDLE->RMW_RD->RMW_WAIT->RMW_WR) against a single-port synchronous SRAM interface.",
        requirements=[
            "Ports: clk, rst, req_valid, req_we, req_strb[3:0], req_addr[7:0], req_wdata[31:0], req_ready(out wire), rsp_valid(out reg), rsp_rdata[31:0](out reg), sram_ce(out reg), sram_we(out reg), sram_addr[7:0](out reg), sram_wdata[31:0](out reg), sram_rdata[31:0].",
            "Full-word write (req_strb==4'b1111) skips RMW read phase; partial strb performs read-merge-write cleanly.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axi_split_id_tracker_4",
        family="axi_bridge_fsm",
        title="4-ID AXI Same-ID Ordering Enforcement & Hazard Stall Bridge",
        difficulty="hard",
        summary="Allows concurrent transactions across distinct 2-bit IDs (0..3) while stalling any new request whose ID already has an unacknowledged transaction in flight.",
        requirements=[
            "Ports: clk, rst, s_valid, s_id[1:0], s_addr[15:0], s_ready(out wire), m_valid(out wire), m_id[1:0](out wire), m_addr[15:0](out wire), m_ready, ack_valid, ack_id[1:0].",
            "If ack_valid arrives on same cycle for the same ID, next cycle cleanly unblocks that ID.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axi_burst_drain_reset_fsm",
        family="axi_bridge_fsm",
        title="AXI4-Full Write Burst Len-Tracker & Safe Abort-Drain FSM",
        difficulty="hard",
        summary="Tracks active write burst remaining beats from awlen; rejects/stalls new AW while active or aborting, and if abort_req asserts mid-burst, absorbs remaining beats cleanly until wlast.",
        requirements=[
            "Ports: clk, rst, abort_req, aw_valid, aw_len[3:0], aw_ready(out wire), w_valid, w_data[31:0], w_last, w_ready(out wire), m_wvalid(out wire), m_wdata[31:0](out wire), m_wlast(out wire), m_wready, len_mismatch_err(out reg).",
            "Flags len_mismatch_err=1 if w_last disagrees with aw_len beat countdown.",
        ],
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize & EDA-verify +100-150 disjoint hard RTL curriculum tasks")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[3] / ".env")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "synth_curriculum_v2_hard.jsonl")
    parser.add_argument(
        "--ledger", type=Path, default=Path(__file__).resolve().parent / "curriculum_v2_usage_ledger.json"
    )
    parser.add_argument(
        "--heldout",
        type=Path,
        nargs="+",
        default=[
            Path(__file__).resolve().parents[1] / "datasets" / "eval.jsonl",
            Path(__file__).resolve().parents[1] / "datasets" / "ood_family.jsonl",
            Path(__file__).resolve().parent / "synth_train_hard.jsonl",
        ],
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--extra-bugs-per-design", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--swap-providers", action="store_true")
    args = parser.parse_args(argv)

    env = base_synth._load_env(args.env_file)
    for k in ("NEBIUS_API_KEY", "BASETEN_API_KEY"):
        if not env.get(k):
            raise SystemExit(f"Missing {k} in {args.env_file}")

    tools = resolve_eda_tools()
    heldout_rows: list[dict[str, Any]] = []
    for hp in args.heldout:
        if hp.exists():
            heldout_rows.extend(load_jsonl(hp))

    accepted = load_jsonl(args.out) if args.out.exists() else []
    seen_modules = {r["module_name"].lower() for r in accepted}
    lock = threading.Lock()
    providers = ["baseten", "nebius"] if args.swap_providers else ["nebius", "baseten"]
    ledger_events: list[dict[str, Any]] = []
    if args.ledger.exists():
        try:
            ledger_events = json.loads(args.ledger.read_text(encoding="utf-8")).get("events", [])
        except json.JSONDecodeError:
            ledger_events = []

    selected = CURRICULUM_V2_BLUEPRINTS[: args.limit] if args.limit is not None else CURRICULUM_V2_BLUEPRINTS

    def _run_bp(item: tuple[int, base_synth.Blueprint]) -> None:
        idx, bp = item
        if bp.module_name.lower() in seen_modules:
            return
        provider = providers[idx % 2]
        model = base_synth.DEFAULT_ENDPOINTS[provider][(idx // 2) % len(base_synth.DEFAULT_ENDPOINTS[provider])]
        api_key = env["NEBIUS_API_KEY"] if provider == "nebius" else env["BASETEN_API_KEY"]
        base_synth._log(f"[v2 {idx + 1}/{len(selected)}] {bp.module_name} ({bp.family}) via {provider}:{model}")
        cand, calls, status = base_synth._synthesize_one(
            bp, provider=provider, model=model, api_key=api_key, tools=tools
        )
        extra_vars: list[dict[str, Any]] = []
        if cand is not None and args.extra_bugs_per_design > 0 and cand:
            extra_vars = exp_bp._make_extra_bug_variants(
                cand[0],
                provider=provider,
                model=model,
                api_key=api_key,
                tools=tools,
                max_extra_bugs=args.extra_bugs_per_design,
            )
        with lock:
            ledger_events.append(
                {
                    "module_name": bp.module_name,
                    "family": bp.family,
                    "provider": provider,
                    "model": model,
                    "status": status,
                    "calls": calls,
                    "extra_bugs": len(extra_vars),
                }
            )
            args.ledger.write_text(json.dumps({"events": ledger_events}, indent=2), encoding="utf-8")
            if cand is None:
                base_synth._log(f"  [fail] {bp.module_name}: {status[:140]}")
                return
            all_new = cand + extra_vars
            audit = audit_contamination(all_new, heldout_rows)
            if not audit["clean"]:
                base_synth._log(
                    f"  [reject contam] {bp.module_name}: {audit['exact_violation_count']} exact, {audit['near_duplicate_count']} near"
                )
                return
            deduped = [r for r in all_new if r["module_name"].lower() not in seen_modules]
            if not deduped:
                return
            accepted.extend(deduped)
            seen_modules.update(r["module_name"].lower() for r in deduped)
            with args.out.open("w", encoding="utf-8") as fh:
                for r in accepted:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            base_synth._log(f"  [ok] {bp.module_name} -> +{len(deduped)} rows (total={len(accepted)})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_bp, (i, bp)) for i, bp in enumerate(selected)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    base_synth._log(f"Curriculum v2 synthesis done: total={len(accepted)} rows in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
