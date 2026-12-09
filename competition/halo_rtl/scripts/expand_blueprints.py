# SPDX-License-Identifier: Apache-2.0
"""Additional 36 clean-room hard RTL blueprints + multi-bug generator to scale `synth_train_hard.jsonl` to 100-180+ tasks.

Covers all 8 non-overlapping families (`bus_slave`, `mem_ctrl`, `cdc_sync`, `pkt_sched`,
`codec_ecc`, `serial_ctrl`, `timer_pwm`, `hazard_pipe`) with zero overlap against
`eval.jsonl` or `ood_family.jsonl` (`dsp_pipe`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_rtl_tasks as base_synth  # noqa: E402
from dedup_audit import audit_contamination, load_jsonl  # noqa: E402
from halo_rtl.families.common import RTLTask, compute_spec_hash  # noqa: E402
from halo_rtl.verifier import format_sdpg_feedback, resolve_eda_tools, verify_rtl  # noqa: E402

EXTRA_BLUEPRINTS: list[base_synth.Blueprint] = [
    # --- bus_slave ---
    base_synth.Blueprint(
        module_name="apb3_gpio_irq_ctrl",
        family="bus_slave",
        title="APB3 8-Pin GPIO Controller with Edge/Level Interrupts",
        difficulty="hard",
        summary="APB3 slave controlling 8-bit direction, output data, input sync, rising/falling edge capture, and masked IRQ line.",
        requirements=[
            "Ports: clk, rst, psel, penable, pwrite, paddr[4:0], pwdata[31:0], gpio_in[7:0], gpio_out[7:0](out reg), gpio_oe[7:0](out reg), pready(out wire), prdata[31:0](out reg), irq_o(out wire).",
            "Registers at 0x00 DIR[7:0], 0x04 OUT[7:0], 0x08 IN_SYNC (RO), 0x0C EDGE_TYPE (0=rising,1=falling), 0x10 IRQ_EN[7:0], 0x14 IRQ_STAT (W1C).",
            "2-FF sync gpio_in, detect edge per pin, latch into IRQ_STAT; irq_o = |(IRQ_STAT & IRQ_EN).",
        ],
    ),
    base_synth.Blueprint(
        module_name="wb_b4_timer_cmp",
        family="bus_slave",
        title="Wishbone B4 16-Bit Prescaled Timer with Compare Match",
        difficulty="hard",
        summary="Wishbone B4 register slave implementing 16-bit free/auto-reload timer, prescaler, and compare-match IRQ.",
        requirements=[
            "Ports: clk, rst, cyc_i, stb_i, we_i, adr_i[3:0], dat_i[15:0], ack_o(out reg), dat_o(out reg [15:0]), irq_o(out wire).",
            "0x0 CTRL (bit0=en, bit1=auto_reload, bit2=irq_en), 0x2 PRESCALE[7:0], 0x4 CMP[15:0], 0x6 CNT (RW/RO), 0x8 STATUS (bit0=match W1C).",
            "Zero-wait ack_o on cyc_i && stb_i; timer increments on prescaler terminal count and sets STATUS[0] on CNT==CMP.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axil_fifo_bridge",
        family="bus_slave",
        title="AXI4-Lite 8-Deep TX/RX Command-Status Register Bridge",
        difficulty="hard",
        summary="AXI4-Lite slave with an internal 8x32 write-push / read-pop data FIFO at 0x0 and status register at 0x4.",
        requirements=[
            "Standard AXI4-Lite 32-bit slave ports with awaddr[2:0], araddr[2:0], plus count_o[3:0] status.",
            "Writing 0x0 pushes wdata into 8x32 FIFO if !full (else returns SLVERR 2'b10); reading 0x0 pops FIFO if !empty (else SLVERR).",
            "Reading 0x4 returns {26'd0, full, empty, count_o}.",
        ],
    ),
    base_synth.Blueprint(
        module_name="apb4_pprot_pstrb_regs",
        family="bus_slave",
        title="APB4 Byte-Strobe & Privilege-Checked Config Bank",
        difficulty="hard",
        summary="AMBA APB4 slave enforcing pstrb[3:0] byte enables and pprot[0] privileged-only write protection with pslverr.",
        requirements=[
            "Ports: clk, rst, psel, penable, pwrite, paddr[3:0], pwdata[31:0], pstrb[3:0], pprot[2:0], pready(out wire), prdata[31:0](out reg), pslverr(out reg).",
            "4x32-bit registers at 0x0..0xC; regs 0x8 and 0xC require pprot[0]==1 for writes, else assert pslverr=1 and drop write.",
            "On valid write, update only byte lanes where pstrb[b]==1.",
        ],
    ),
    # --- mem_ctrl ---
    base_synth.Blueprint(
        module_name="sdram_refresh_timer_fsm",
        family="mem_ctrl",
        title="SDRAM Auto-Refresh Scheduler & Bank Idle Arbiter",
        difficulty="hard",
        summary="Generates periodic highest-priority auto-refresh commands every ref_period cycles while respecting tRP/tRFC command spacing.",
        requirements=[
            "Ports: clk, rst, ref_period[7:0], t_rfc[3:0], host_req, bank_busy, ref_ack_host(out wire), cmd_refresh(out reg), cmd_precharge(out reg), host_grant(out wire), ref_pending(out wire).",
            "Refresh counter counts down from ref_period and increments pending counter (up to 4) on zero.",
            "When ref_pending && !bank_busy, issue cmd_precharge (1 cycle) -> cmd_refresh (1 cycle) -> wait t_rfc cycles before allowing host_grant=1.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dual_port_ram_bypass",
        family="mem_ctrl",
        title="True-Read-First / Write-Forwarding 32x16 Dual-Port Memory Ctrl",
        difficulty="hard",
        summary="Wraps a 32x16 memory with simultaneous read-write address collision detection and write-to-read bypass forwarding.",
        requirements=[
            "Ports: clk, rst, wr_en, wr_addr[4:0], wr_data[15:0], rd_en, rd_addr[4:0], bypass_en, rd_valid(out reg), rd_data[15:0](out reg), collision_o(out reg).",
            "On posedge clk when wr_en && rd_en && (wr_addr == rd_addr): collision_o<=1; if bypass_en=1, rd_data<=wr_data (write-first), else rd_data<=old mem[rd_addr] (read-first).",
        ],
    ),
    base_synth.Blueprint(
        module_name="scratchpad_banked_2bank",
        family="mem_ctrl",
        title="2-Bank Interleaved Scratchpad Arbiter with Bank-Conflict Stall",
        difficulty="hard",
        summary="Routes 2 host ports (P0 priority, P1 secondary) to 2 interleaved 16x16 memory banks (bank = addr[0]) with conflict stall.",
        requirements=[
            "Ports: clk, rst, p0_req, p0_we, p0_addr[4:0], p0_wdata[15:0], p1_req, p1_we, p1_addr[4:0], p1_wdata[15:0], p0_gnt(out wire), p1_gnt(out wire), p0_rdata[15:0](out reg), p1_rdata[15:0](out reg), bank_conflict(out wire).",
            "Both ports execute simultaneously if accessing different banks (p0_addr[0] != p1_addr[0]). On same bank, P0 wins and P1 stalls (p1_gnt=0, bank_conflict=1).",
        ],
    ),
    base_synth.Blueprint(
        module_name="lifo_stack_16x16",
        family="mem_ctrl",
        title="16x16 Hardware Call/Data LIFO Stack with Push-Pop Bypass",
        difficulty="hard",
        summary="Synchronous 16-entry LIFO stack supporting push, pop, simultaneous push+pop top-replace, full/empty, and overflow/underflow flags.",
        requirements=[
            "Ports: clk, rst, push, pop, din[15:0], dout[15:0](out wire), full(out wire), empty(out wire), count[4:0](out reg), err_ovf(out reg), err_unf(out reg).",
            "Simultaneous push && pop when !empty replaces top-of-stack without changing count; simultaneous push && pop when empty acts as push.",
            "dout combinationally mirrors top-of-stack (0 when empty).",
        ],
    ),
    # --- cdc_sync ---
    base_synth.Blueprint(
        module_name="level_debounce_edge_sync",
        family="cdc_sync",
        title="3-FF Glitch-Filter Debouncer & Dual-Edge Detector",
        difficulty="hard",
        summary="Synchronizes noisy async input through 2 FFs, requires N stable cycles to update clean state, and emits 1-cycle rise/fall strobes.",
        requirements=[
            "Ports: clk, rst, async_in, stable_cycles[3:0], clean_out(out reg), rise_pulse(out reg), fall_pulse(out reg).",
            "After 2-FF sync, increment stability counter only while sync_ff2 != clean_out; reset counter if sync_ff2 == clean_out.",
            "When counter reaches stable_cycles, toggle clean_out and pulse rise_pulse or fall_pulse for 1 cycle.",
        ],
    ),
    base_synth.Blueprint(
        module_name="mcp_data_bus_sync",
        family="cdc_sync",
        title="Multi-Cycle Path (MCP) Valid-Enable Data Bus Synchronizer",
        difficulty="hard",
        summary="Transfers a 16-bit multi-bit bus across a toggle-synchronized MCP pulse gate so data is captured stably with zero bit skew.",
        requirements=[
            "Ports: clk, rst, src_valid, src_data[15:0], src_ready(out wire), dst_valid(out reg), dst_data[15:0](out reg), req_tog_in, ack_tog_out(out reg), req_tog_out(out reg), ack_tog_in.",
            "Latch src_data into holding reg on src_valid && src_ready and toggle req_tog_out; synchronize ack_tog_in with 2 FFs to deassert busy.",
            "Destination side 2-FF syncs req_tog_in, detects toggle edge, captures holding reg onto dst_data, pulses dst_valid=1, and toggles ack_tog_out.",
        ],
    ),
    base_synth.Blueprint(
        module_name="clk_switch_glitchfree",
        family="cdc_sync",
        title="Synchronized Break-Before-Make Clock-Enable Multiplexer Ctrl",
        difficulty="hard",
        summary="Selects between two clock-enable domains (en0/en1) with explicit 2-cycle break-before-make interlock so active0 & active1 never overlap.",
        requirements=[
            "Ports: clk, rst, sel_clk1, gate0_ack, gate1_ack, en0(out reg), en1(out reg), switching(out wire).",
            "To switch from 0 to 1: deassert en0=0, wait until !gate0_ack for 2 consecutive cycles, then assert en1=1. Symmetric for 1 to 0.",
            "Invariant: en0 && en1 is ALWAYS 0.",
        ],
    ),
    # --- pkt_sched ---
    base_synth.Blueprint(
        module_name="leaky_bucket_policer",
        family="pkt_sched",
        title="Dual-Rate Leaky-Bucket Packet Policer (Green/Yellow/Red)",
        difficulty="hard",
        summary="srTCM-style single-rate two-bucket meter classifying arriving packets into green/yellow/red based on committed (C) and excess (E) token buckets.",
        requirements=[
            "Ports: clk, rst, cir_refill[7:0], cbs_max[15:0], ebs_max[15:0], pkt_valid, pkt_bytes[11:0], color_valid(out reg), color_code[1:0](out reg) (0=green,1=yellow,2=red), c_tokens(out reg [15:0]), e_tokens(out reg [15:0]).",
            "Each cycle refill C up to cbs_max; overflow tokens spill into E up to ebs_max.",
            "On pkt_valid: if C >= pkt_bytes -> GREEN and subtract from C; else if E >= pkt_bytes -> YELLOW and subtract from E; else RED.",
        ],
    ),
    base_synth.Blueprint(
        module_name="tdm_8slot_calendar_arb",
        family="pkt_sched",
        title="Programmable 8-Slot TDM Calendar Scheduler with Work-Conserving Fallback",
        difficulty="hard",
        summary="8-slot programmable TDM calendar selecting from 4 channels, falling back to lowest-index active channel if slot owner is idle.",
        requirements=[
            "Ports: clk, rst, slot_wr, slot_idx[2:0], slot_chan[1:0], ch_req[3:0], out_ready, gnt_valid(out reg), gnt_chan[1:0](out reg), cur_slot[2:0](out reg).",
            "Advance cur_slot mod 8 when out_ready=1. Check preferred channel = cal[cur_slot]; if ch_req[preferred], grant it; else if |ch_req, grant lowest-index active channel; else gnt_valid=0.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axis_header_inserter",
        family="pkt_sched",
        title="AXI4-Stream 1-Beat Metadata Header Prepender",
        difficulty="hard",
        summary="Prepends a 32-bit header word at the start of every incoming AXI4-Stream packet while holding off s_tready during header beat.",
        requirements=[
            "Ports: clk, rst, hdr_word[31:0], s_tvalid, s_tready(out wire), s_tdata[31:0], s_tlast, m_tvalid(out reg), m_tready, m_tdata[31:0](out reg), m_tlast(out reg).",
            "On idle SOP (s_tvalid && !in_pkt), emit hdr_word with m_tlast=0 first (s_tready=0 on this beat), then stream payload beats until s_tlast.",
        ],
    ),
    base_synth.Blueprint(
        module_name="age_prio_pkt_arb4",
        family="pkt_sched",
        title="4-Port Age-Based Anti-Starvation Packet Arbiter",
        difficulty="hard",
        summary="4-input arbiter incrementing per-port wait age counters while stalled; grants oldest waiting requester (lowest index on tie) and resets its age.",
        requirements=[
            "Ports: clk, rst, req[3:0], ack_ready, gnt[3:0](out reg), max_age_hit(out wire).",
            "Each port has 4-bit saturating age counter: increments when req[i] && !granted, resets to 0 when granted or !req[i].",
            "Select active port with largest age[i] (tie-break: port 0 > 1 > 2 > 3).",
        ],
    ),
    # --- codec_ecc ---
    base_synth.Blueprint(
        module_name="crc32c_castagnoli_8b",
        family="codec_ecc",
        title="Single-Cycle 8-Bit Parallel CRC-32C (Castagnoli 0x1EDC6F41)",
        difficulty="hard",
        summary="Reflected IEEE/iSCSI CRC-32C generator & residue checker processing 8 data bits per clock cycle with init/xorout.",
        requirements=[
            "Ports: clk, rst, init_en, data_valid, data_in[7:0], crc_out(out wire [31:0]), crc_raw_reg(out reg [31:0]).",
            "Uses reflected polynomial 32'h82F63B78 (LSB-first Castagnoli), init=32'hFFFF_FFFF, xorout=32'hFFFF_FFFF.",
            "crc_out = crc_raw_reg ^ 32'hFFFF_FFFF.",
        ],
    ),
    base_synth.Blueprint(
        module_name="bch_15_7_2err_codec",
        family="codec_ecc",
        title="(15,7) Systematic Binary Block Encoder & Syndrome Checker",
        difficulty="hard",
        summary="Systematic GF(2) generator x^8 + x^7 + x^6 + x^4 + 1 (9'h1D1) encoder and 8-bit syndrome calculator.",
        requirements=[
            "Ports: clk, rst, enc_en, msg_in[6:0], enc_word(out reg [14:0]), dec_en, rx_word[14:0], syndrome(out reg [7:0]), err_detected(out wire), msg_out(out reg [6:0]).",
            "Encoder computes 8-bit remainder of (msg_in << 8) mod 9'b111010001 and forms {msg_in, rem[7:0]}.",
            "Decoder computes rx_word mod 9'b111010001 into syndrome; err_detected = |syndrome.",
        ],
    ),
    base_synth.Blueprint(
        module_name="cobs_byte_stuffer",
        family="codec_ecc",
        title="Streaming Zero-Delimiter Byte Escaper (SLIP Framing Encoder)",
        difficulty="hard",
        summary="SLIP framing byte-stuffer replacing 0xC0 with (0xDB, 0xDC) and 0xDB with (0xDB, 0xDD), appending trailing 0xC0 on end-of-frame.",
        requirements=[
            "Ports: clk, rst, in_valid, in_data[7:0], in_eof, in_ready(out wire), out_valid(out reg), out_data[7:0](out reg), out_ready.",
            "Stalls in_ready=0 whenever inserting second escape byte or trailing 0xC0 delimiter.",
        ],
    ),
    base_synth.Blueprint(
        module_name="run_length_enc_8b",
        family="codec_ecc",
        title="Streaming Run-Length Encoder (RLE) with Flush-on-EOF",
        difficulty="hard",
        summary="Compresses consecutive identical 8-bit bytes into (count[7:0], value[7:0]) pairs, emitting immediately on value change, max count 255, or eof.",
        requirements=[
            "Ports: clk, rst, in_valid, in_data[7:0], in_eof, in_ready(out wire), out_valid(out reg), out_count[7:0](out reg), out_byte[7:0](out reg), out_eof(out reg), out_ready.",
            "When incoming byte != active run byte (or run_count == 255), emit current run first before starting new run.",
        ],
    ),
    # --- serial_ctrl ---
    base_synth.Blueprint(
        module_name="spi_slave_reg_if",
        family="serial_ctrl",
        title="SPI Mode-0 Slave 8-Bit Command-Data Register Interface",
        difficulty="hard",
        summary="Synchronous oversampled SPI Mode-0 slave parsing [7]=rw, [6:0]=addr in byte 0 and reading/writing 4 internal registers in byte 1.",
        requirements=[
            "Ports: clk, rst, sclk, cs_n, mosi, miso(out reg), reg0_o(out reg [7:0]), reg1_o(out reg [7:0]), wr_strobe(out reg).",
            "Synchronize sclk, cs_n, mosi with 2 FFs; shift MOSI on rising sclk edge and update MISO on falling sclk edge.",
            "Byte 0 bits [7] (1=write,0=read) and [1:0] select reg 0..3; byte 1 writes or shifts out selected reg.",
        ],
    ),
    base_synth.Blueprint(
        module_name="lin_sync_autobaud_rx",
        family="serial_ctrl",
        title="LIN Break-Field Detector & 0x55 Auto-Baud Period Estimator",
        difficulty="hard",
        summary="Detects >=13-bit dominant low LIN break followed by delimiter and measures 8 bit periods across the 0x55 sync byte.",
        requirements=[
            "Ports: clk, rst, rx_in, base_div[7:0], baud_valid(out reg), est_bit_ticks[11:0](out reg), break_seen(out reg).",
            "Count consecutive low samples during BREAK; on rising edge after >=13*base_div cycles assert break_seen and measure 5 falling-to-falling edges of 0x55 (8 bit times) dividing by 8.",
        ],
    ),
    base_synth.Blueprint(
        module_name="onewire_bit_master",
        family="serial_ctrl",
        title="1-Wire Master Slot Engine (Reset/Presence, Write-0/1, Read-Bit)",
        difficulty="hard",
        summary="Cycle-counted 1-Wire physical slot generator using tick_1us_en to drive open-drain reset pulse, presence sample, and read/write time slots.",
        requirements=[
            "Ports: clk, rst, tick_1us_en, cmd_valid, cmd_op[1:0] (0=RST,1=WR0,2=WR1,3=RD), dq_in, cmd_ready(out wire), done_valid(out reg), rx_bit(out reg), presence_ok(out reg), dq_oe(out reg).",
            "RST: pull low 480 ticks, release, sample presence at +70 ticks, finish at 960 ticks. WR0: low 60, release 10. WR1: low 6, release 64. RD: low 6, release, sample at +9, finish at 70.",
        ],
    ),
    base_synth.Blueprint(
        module_name="jtag_tap_16state_fsm",
        family="serial_ctrl",
        title="IEEE 1149.1 JTAG 16-State TAP Controller & IR/BYPASS Register",
        difficulty="hard",
        summary="Full 16-state IEEE 1149.1 TAP FSM with 4-bit Instruction Register (IDCODE=4'h1, BYPASS=4'hF) and 32-bit IDCODE shifter.",
        requirements=[
            "Ports: clk, rst, tck_en, trst_n, tms, tdi, tdo(out reg), tap_state[3:0](out reg), ir_reg[3:0](out reg).",
            "Transitions strictly on tck_en=1 per IEEE 1149.1 next-state table; synchronous trst_n==0 forces Test-Logic-Reset (4'd0) and loads IDCODE=32'h1A2B3C01 into DR.",
        ],
    ),
    # --- timer_pwm ---
    base_synth.Blueprint(
        module_name="quadrature_ab_decoder",
        family="timer_pwm",
        title="4x Quadrature Encoder Decoder with Direction & Index Latch",
        difficulty="hard",
        summary="2-FF synchronizes ch_a/ch_b/idx, decodes all 4 quadrature state transitions per cycle into up/down position count, and flags illegal skip error.",
        requirements=[
            "Ports: clk, rst, ch_a, ch_b, idx, clear_pos, pos[15:0](out reg), dir_cw(out reg), err_illegal(out reg), idx_latch[15:0](out reg).",
            "Valid Gray transitions increment/decrement 16-bit pos; simultaneous A&B toggle sets sticky err_illegal=1 until clear_pos.",
        ],
    ),
    base_synth.Blueprint(
        module_name="edge_input_capture_4ch",
        family="timer_pwm",
        title="4-Channel Timestamp Input Capture Unit with Overflow Flag",
        difficulty="hard",
        summary="Free-running 16-bit timer capturing timestamp into per-channel registers on synchronized rising edges with unread-overwrite flag.",
        requirements=[
            "Ports: clk, rst, en, ch_in[3:0], rd_ack[3:0], timer_cnt(out reg [15:0]), cap_valid(out reg [3:0]), cap_ovf(out reg [3:0]), cap0(out reg [15:0]), cap1(out reg [15:0]), cap2(out reg [15:0]), cap3(out reg [15:0]).",
            "On rising edge of ch_in[i]: latch timer_cnt into cap[i]; if cap_valid[i] && !rd_ack[i], set cap_ovf[i]<=1.",
        ],
    ),
    base_synth.Blueprint(
        module_name="pdm_1bit_sigma_delta_dac",
        family="timer_pwm",
        title="First-Order Error-Feedback 1-Bit PDM / Sigma-Delta Modulator",
        difficulty="hard",
        summary="12-bit unsigned input PDM modulator accumulating quantization error in 13-bit accumulator to emit 1-bit high-frequency pulse stream.",
        requirements=[
            "Ports: clk, rst, en, pcm_in[11:0], pdm_out(out reg), acc_dbg(out wire [12:0]).",
            "On en=1: sum = {1'b0, acc[11:0]} + {1'b0, pcm_in}; pdm_out <= sum[12]; acc[11:0] <= sum[11:0].",
            "Testbench verifies average density of pdm_out over 256/512 cycles matches pcm_in / 4096 within exact accumulator math.",
        ],
    ),
    # --- hazard_pipe ---
    base_synth.Blueprint(
        module_name="tlb_4entry_asid_cam",
        family="hazard_pipe",
        title="4-Entry ASID-Tagged TLB Lookup & Global-Page Replacement Ctrl",
        difficulty="hard",
        summary="4-entry virtual-to-physical TLB supporting ASID matching, global-page bypass, round-robin refill, and ASID-selective flush.",
        requirements=[
            "Ports: clk, rst, lookup_en, vpn[11:0], cur_asid[3:0], wr_en, wr_vpn[11:0], wr_ppn[11:0], wr_asid[3:0], wr_global, flush_all, flush_asid_en, flush_asid[3:0], hit(out wire), ppn_out(out wire [11:0]), miss(out wire).",
            "Entry matches if valid && (vpn_e == vpn) && (global_e || asid_e == cur_asid).",
            "flush_asid_en clears only non-global entries matching flush_asid.",
        ],
    ),
    base_synth.Blueprint(
        module_name="scoreboard_4issue_chk",
        family="hazard_pipe",
        title="In-Order 16-Reg Busy-Bit Scoreboard with Dual-Commit Clear",
        difficulty="hard",
        summary="Tracks 16 architectural registers' pending writeback busy bits, checking RAW/WAW dispatch hazards and clearing up to 2 commits per cycle.",
        requirements=[
            "Ports: clk, rst, disp_valid, disp_rs1[3:0], disp_rs2[3:0], disp_rd[3:0], disp_we, commit0_en, commit0_rd[3:0], commit1_en, commit1_rd[3:0], hazard_stall(out wire), busy_mask(out reg [15:0]).",
            "Reg 0 is never busy. Commit bypass allows dispatch if hazard register is committing in same cycle; disp sets busy[disp_rd] only when disp_valid && disp_we && !hazard_stall.",
        ],
    ),
    base_synth.Blueprint(
        module_name="btb_8entry_direct_pred",
        family="hazard_pipe",
        title="8-Entry Direct-Mapped Branch Target Buffer with 2-Bit Saturating Counter",
        difficulty="hard",
        summary="8-entry BTB storing valid, 9-bit tag, 16-bit target PC, and 2-bit saturating predictor updated on branch resolution.",
        requirements=[
            "Ports: clk, rst, fetch_pc[15:0], pred_taken(out wire), pred_target(out wire [15:0]), upd_valid, upd_pc[15:0], upd_taken, upd_target[15:0], flush_all.",
            "Index = pc[4:2], tag = pc[13:5]. Pred_taken = valid[idx] && (tag[idx]==tag) && cnt[idx][1].",
            "On upd_valid: update tag/target/valid and increment/decrement 2-bit saturating counter.",
        ],
    ),
    base_synth.Blueprint(
        module_name="barrel_shifter_32b_pipe",
        family="hazard_pipe",
        title="2-Stage Pipelined 32-Bit Barrel Shifter (LSL/LSR/ASR/ROR)",
        difficulty="hard",
        summary="2-stage registered 32-bit barrel shifter supporting logical left/right, arithmetic right, rotate right, and pipeline stall/flush.",
        requirements=[
            "Ports: clk, rst, flush, stall, in_valid, op[1:0] (0=LSL,1=LSR,2=ASR,3=ROR), data_in[31:0], shamt[4:0], out_valid(out reg), data_out[31:0](out reg).",
            "Stage 1 performs coarse shift by {shamt[4:3], 3'b000} (0,8,16,24); Stage 2 performs fine shift by shamt[2:0] (0..7) preserving sign bit for ASR and wraparound for ROR.",
        ],
    ),
]


def _make_extra_bug_variants(
    row: dict[str, Any],
    *,
    provider: str,
    model: str,
    api_key: str,
    tools: Any,
    max_extra_bugs: int = 2,
) -> list[dict[str, Any]]:
    """Generate distinct bug_repair tasks from an already-verified design_from_spec row."""
    mod = row["module_name"]
    gold_rtl = row["gold_rtl"]
    tb_sv = row["testbench_sv"]
    variants: list[dict[str, Any]] = []

    bug_flavors = [
        (
            "reset_or_corner",
            "missing or wrong synchronous reset initialization on a control/status register, or off-by-one boundary condition",
        ),
        (
            "handshake_or_latch",
            "missing backpressure/stall guard, inverted priority, or incomplete combinational default causing a subtle simulation mismatch or latch",
        ),
    ]

    for bidx, (flavor, desc) in enumerate(bug_flavors[:max_extra_bugs]):
        v_mod = f"{mod}_v{bidx + 2}"
        v_gold = re.sub(rf"\bmodule\s+{re.escape(mod)}\b", f"module {v_mod}", gold_rtl, count=1)
        v_tb = re.sub(rf"\btb_{re.escape(mod)}\b", f"tb_{v_mod}", tb_sv)
        v_tb = re.sub(rf"\b{re.escape(mod)}\s+dut\b", f"{v_mod} dut", v_tb)

        msgs = [
            {
                "role": "system",
                "content": (
                    f"Introduce ONE subtle bug specifically involving: {desc}. "
                    f"Keep the EXACT module name `{v_mod}` and identical port list. Must compile cleanly in iverilog. "
                    'Return ONE ```json``` `{"bug_tags": ["..."]}` and ONE ```verilog``` block.'
                ),
            },
            {"role": "user", "content": f"```verilog\n{v_gold}\n```"},
        ]
        try:
            reply, _ = base_synth._call_chat(
                provider=provider, api_key=api_key, model=model, messages=msgs, temperature=0.4
            )
            bug_rtl = base_synth._extract_code_block(reply, module_hint=v_mod)
            try:
                t_obj = base_synth._extract_json_block(reply)
                bug_tags = tuple(str(t) for t in (t_obj.get("bug_tags") if isinstance(t_obj, dict) else [flavor]))
            except Exception:
                bug_tags = (flavor,)

            g_rep = verify_rtl(v_gold, v_tb, v_mod, tools=tools)
            b_rep = verify_rtl(bug_rtl, v_tb, v_mod, tools=tools)
            if not g_rep.passed or b_rep.passed or not b_rep.sim.compiled or not format_sdpg_feedback(b_rep).strip():
                continue

            # Replace module name cleanly inside original prompt header & rebuild starter RTL block.
            v_prompt = row["prompt"].replace(
                f"Design a synthesizable Verilog-2001 module named `{mod}`",
                f"Debug and repair the synthesizable Verilog-2001 module `{v_mod}`",
            )
            v_prompt = re.sub(
                r"## Starter RTL \(`[^`]+`\)\n```verilog\n.*?\n```",
                f"## Starter RTL (`{v_mod}.v`)\n```verilog\n{bug_rtl.rstrip()}\n```",
                v_prompt,
                flags=re.DOTALL,
            )

            params = {**(row.get("params") or {}), "variant": f"debug_{flavor}"}
            task = RTLTask(
                task_id=f"synth_{provider}_{row['family']}_{v_mod}_debug",
                family=row["family"],
                mode="debug_repair",
                difficulty=row["difficulty"],
                split="train_synth",
                module_name=v_mod,
                params=params,
                prompt=v_prompt,
                starter_code=bug_rtl,
                testbench_sv=v_tb,
                gold_rtl=v_gold,
                spec_hash=compute_spec_hash(row["family"], "debug_repair", params, bug_tags),
                bug_tags=bug_tags,
            )
            rec = task.to_record()
            rec["provenance"] = {
                **(row.get("provenance") or {}),
                "variant_of": row["task_id"],
                "bug_flavor": flavor,
            }
            variants.append(rec)
        except Exception:
            continue
    return variants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scale clean-room hard RTL tasks using 30 extra blueprints + multi-bug variants"
    )
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[3] / ".env")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "synth_train_hard.jsonl")
    parser.add_argument(
        "--heldout",
        type=Path,
        nargs="+",
        default=[
            Path(__file__).resolve().parents[1] / "datasets" / "eval.jsonl",
            Path(__file__).resolve().parents[1] / "datasets" / "ood_family.jsonl",
        ],
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--extra-bugs-per-design", type=int, default=2)
    parser.add_argument("--backfill-only", action="store_true")
    args = parser.parse_args(argv)

    env = base_synth._load_env(args.env_file)
    tools = resolve_eda_tools()
    heldout_rows: list[dict[str, Any]] = []
    for hp in args.heldout:
        if hp.exists():
            heldout_rows.extend(load_jsonl(hp))

    accepted = load_jsonl(args.out) if args.out.exists() else []
    seen_modules = {r["module_name"].lower() for r in accepted}
    lock = threading.Lock()

    providers = ["nebius", "baseten"]

    def _run_extra_bp(item: tuple[int, base_synth.Blueprint]) -> None:
        idx, bp = item
        if bp.module_name.lower() in seen_modules:
            return
        provider = providers[idx % 2]
        model = base_synth.DEFAULT_ENDPOINTS[provider][(idx // 2) % len(base_synth.DEFAULT_ENDPOINTS[provider])]
        api_key = env["NEBIUS_API_KEY"] if provider == "nebius" else env["BASETEN_API_KEY"]
        base_synth._log(f"[extra {idx + 1}/{len(EXTRA_BLUEPRINTS)}] {bp.module_name} via {provider}:{model}")
        cand, _, status = base_synth._synthesize_one(bp, provider=provider, model=model, api_key=api_key, tools=tools)
        if cand is None:
            base_synth._log(f"  [fail] {bp.module_name}: {status[:140]}")
            return
        extra_vars = []
        if args.extra_bugs_per_design > 0 and cand:
            extra_vars = _make_extra_bug_variants(
                cand[0],
                provider=provider,
                model=model,
                api_key=api_key,
                tools=tools,
                max_extra_bugs=args.extra_bugs_per_design,
            )
        all_new = cand + extra_vars
        with lock:
            audit = audit_contamination(all_new, heldout_rows)
            if not audit["clean"]:
                base_synth._log(f"  [reject contam] {bp.module_name}")
                return
            # Ensure unique module_name and spec_hash across accepted rows.
            deduped = [r for r in all_new if r["module_name"].lower() not in seen_modules]
            if not deduped:
                return
            accepted.extend(deduped)
            seen_modules.update(r["module_name"].lower() for r in deduped)
            with args.out.open("w", encoding="utf-8") as fh:
                for r in accepted:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            base_synth._log(f"  [ok] {bp.module_name} -> +{len(all_new)} rows (total={len(accepted)})")

    if not args.backfill_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_extra_bp, (i, bp)) for i, bp in enumerate(EXTRA_BLUEPRINTS)]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    # Backfill extra bug variants for any existing design_from_spec rows that don't yet have v2/v3 variants.
    design_rows = [r for r in accepted if r["mode"] == "design_from_spec"]
    to_backfill = [r for r in design_rows if f"{r['module_name']}_v2".lower() not in seen_modules]
    if to_backfill and args.extra_bugs_per_design > 0:
        base_synth._log(f"Backfilling extra bug variants for {len(to_backfill)} existing designs...")

        def _backfill_one(idx_row: tuple[int, dict[str, Any]]) -> None:
            idx, row = idx_row
            provider = providers[idx % 2]
            model = base_synth.DEFAULT_ENDPOINTS[provider][(idx // 2) % len(base_synth.DEFAULT_ENDPOINTS[provider])]
            api_key = env["NEBIUS_API_KEY"] if provider == "nebius" else env["BASETEN_API_KEY"]
            vars_out = _make_extra_bug_variants(
                row,
                provider=provider,
                model=model,
                api_key=api_key,
                tools=tools,
                max_extra_bugs=args.extra_bugs_per_design,
            )
            if not vars_out:
                return
            with lock:
                audit = audit_contamination(vars_out, heldout_rows)
                if not audit["clean"]:
                    return
                deduped = [r for r in vars_out if r["module_name"].lower() not in seen_modules]
                if deduped:
                    accepted.extend(deduped)
                    seen_modules.update(r["module_name"].lower() for r in deduped)
                    with args.out.open("w", encoding="utf-8") as fh:
                        for r in accepted:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    base_synth._log(
                        f"  [backfill] {row['module_name']} -> +{len(deduped)} variants (total={len(accepted)})"
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_backfill_one, (i, r)) for i, r in enumerate(to_backfill)]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    base_synth._log(f"Finished scaling: total={len(accepted)} rows in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
