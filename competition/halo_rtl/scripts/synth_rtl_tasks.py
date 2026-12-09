# SPDX-License-Identifier: Apache-2.0
"""Clean-room hard RTL task synthesis & EDA verification via Nebius Token Factory & Baseten Model API.

Uses a 3-stage EDA-in-the-loop pipeline per blueprint:
  Stage 1: Synthesize port schema, spec bullets, and Verilog-2001 gold_rtl -> verify Verilator + Yosys + hygiene.
  Stage 2: Synthesize self-checking SystemVerilog testbench tb_<module> -> verify iverilog/vvp pass on gold & fail on zero-stub.
  Stage 3: Synthesize subtle buggy_rtl -> verify clean compile + causal failure diagnostics.

Every accepted row is audited against held-out `eval.jsonl` and `ood_family.jsonl` for zero overlap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HALO_RTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HALO_RTL_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dedup_audit import audit_contamination, load_jsonl  # noqa: E402
from halo_rtl.families.common import Port, RTLTask, build_prompt, build_stub_rtl, compute_spec_hash  # noqa: E402
from halo_rtl.verifier import (  # noqa: E402
    check_rtl_hygiene,
    format_lint_observation,
    format_sdpg_feedback,
    format_synth_observation,
    resolve_eda_tools,
    run_verilator_lint,
    run_yosys_synth,
    verify_rtl,
)

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"

DEFAULT_ENDPOINTS = {
    "nebius": [
        "openai/gpt-oss-120b",
    ],
    "baseten": [
        "openai/gpt-oss-120b",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast",
        "zai-org/GLM-5.3-Fast",
    ],
}

_BASETEN_LOCK = threading.Lock()
_LAST_BASETEN_TS = 0.0


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


@dataclass(frozen=True)
class Blueprint:
    module_name: str
    family: str
    title: str
    difficulty: str
    summary: str
    requirements: list[str]


BLUEPRINTS: list[Blueprint] = [
    Blueprint(
        module_name="apb3_cfg_regs",
        family="bus_slave",
        title="APB3 4-Register Peripheral Slave with W1C Status & Error Response",
        difficulty="hard",
        summary="AMBA APB3 synchronous slave (32-bit data, 8-bit byte-addressed addr) with 1-wait-state read/write, RW/RO/W1C registers, and pslverr on unmapped addresses.",
        requirements=[
            "Ports: clk, rst (active-high sync), psel, penable, pwrite, paddr[7:0], pwdata[31:0], irq_set[3:0], pready (out), prdata[31:0] (out), pslverr (out).",
            "Register map: 0x00 CTRL (RW, reset 0, bits [3:0] writable, [31:4] tied 0), 0x04 THRESH (RW, reset 32'h0000_00FF, bits [15:0] writable), 0x08 STATUS (W1C on bits [3:0] from irq_set[3:0], reset 0), 0x0C REV_ID (RO fixed 32'hA3B3_0104, writes set pslverr=1).",
            "APB3 transaction completes on ACCESS phase (psel && penable) with pready=0 on first ACCESS cycle and pready=1 on second ACCESS cycle. Any address outside {0x00,0x04,0x08,0x0C} or write to 0x0C asserts pslverr=1 on the pready cycle.",
            "irq_set[3:0] latches sticky bits into STATUS on any clk edge; if W1C write coincides with irq_set[i]=1 on the same cycle, irq_set[i] wins.",
        ],
    ),
    Blueprint(
        module_name="wb_b4_pipelined_slave",
        family="bus_slave",
        title="Wishbone B4 Pipelined Register & Scratchpad Slave",
        difficulty="hard",
        summary="Wishbone B4 pipelined slave supporting byte-enable sel_i, 16x32-bit scratchpad RAM, single-cycle backpressure stall_o when busy_in=1, and err_o on out-of-range addr.",
        requirements=[
            "Ports: clk, rst, cyc_i, stb_i, we_i, adr_i[5:0], dat_i[31:0], sel_i[3:0], busy_in, ack_o (out reg), stall_o (out wire), err_o (out reg), dat_o (out reg [31:0]).",
            "Word address adr_i[3:0] indexes 16 32-bit words; adr_i[5:4]!=0 is out-of-range.",
            "stall_o = cyc_i & busy_in (combinational). An incoming request is accepted when cyc_i && stb_i && !stall_o.",
            "Accepted valid address drives ack_o=1 and err_o=0 on next posedge clk (updating only bytes where sel_i[k]==1 on write, returning full 32-bit word on read). Accepted out-of-range address drives ack_o=0, err_o=1 on next posedge.",
            "When cyc_i==0, ack_o and err_o deassert.",
        ],
    ),
    Blueprint(
        module_name="axil_csr_rendezvous",
        family="bus_slave",
        title="AXI4-Lite Slave with Decoupled AW/W Rendezvous and Read Channel",
        difficulty="hard",
        summary="AXI4-Lite 32-bit slave handling independent AW and W arrival order (AW before W, W before AW, or simultaneous), 4x32-bit registers, BVALID/BREADY, AR/R channel.",
        requirements=[
            "Ports: clk, rst, awvalid, awready(out), awaddr[3:0], wvalid, wready(out), wdata[31:0], wstrb[3:0], bvalid(out), bready, bresp[1:0](out), arvalid, arready(out), araddr[3:0], rvalid(out), rready, rdata[31:0](out), rresp[1:0](out).",
            "4 word-aligned RW registers at byte addresses 0x0, 0x4, 0x8, 0xC. Unaligned addr[1:0]!=0 returns SLVERR (2'b10); valid aligned returns OKAY (2'b00).",
            "AW and W channels latch independently when no write response is pending; once both AW and W have been accepted, execute byte-strobed write and assert bvalid until bvalid && bready.",
            "AR channel accepts one read when !rvalid, latches data and rresp, holds rvalid until rvalid && rready.",
        ],
    ),
    Blueprint(
        module_name="wb_b4_2m_arbiter",
        family="bus_slave",
        title="Wishbone B4 2-Master Locked-Cycle Bus Arbiter",
        difficulty="hard",
        summary="2-master Wishbone B4 arbiter holding grant for the entire cyc_i assertion, alternating priority fairly on consecutive transactions, and muxing bus signals.",
        requirements=[
            "Inputs: clk, rst, m0_cyc, m0_stb, m0_we, m0_adr[7:0], m0_dat[15:0], m1_cyc, m1_stb, m1_we, m1_adr[7:0], m1_dat[15:0], s_ack, s_stall, s_dat[15:0].",
            "Outputs: gnt[1:0] (one-hot or 00), s_cyc, s_stb, s_we, s_adr[7:0], s_dat_o[15:0], m0_ack, m1_ack, m0_stall, m1_stall, m_dat_o[15:0].",
            "Once a master is granted (gnt!=0), keep grant locked while its cyc remains 1. When cyc drops to 0, release grant and flip last_grant priority.",
            "If both request simultaneously while idle, pick !last_grant. Non-granted requesting master sees stall=1.",
        ],
    ),
    Blueprint(
        module_name="sram_waitstate_ctrl",
        family="mem_ctrl",
        title="Programmable Wait-State External SRAM Controller",
        difficulty="hard",
        summary="Synchronous host interface to asynchronous SRAM bus with programmable wait cycles (1..7), explicit setup/write-pulse/hold FSM states, and clean oe_n/we_n turnaround.",
        requirements=[
            "Host ports: clk, rst, req_valid, req_we, req_addr[9:0], req_wdata[15:0], wait_cfg[2:0] (min 1), req_ready(out), resp_valid(out), resp_rdata[15:0](out).",
            "SRAM ports: sram_addr[9:0](out), sram_cs_n(out), sram_we_n(out), sram_oe_n(out), sram_wdata[15:0](out), sram_wdata_oe(out), sram_rdata[15:0](in).",
            "FSM: IDLE -> SETUP (1 cycle, cs_n=0, addr valid, we_n=1, oe_n=req_we?1:0) -> ACCESS (wait_cfg cycles, we_n=!req_we, wdata_oe=req_we) -> HOLD (1 cycle, we_n=1, cs_n=0, latch sram_rdata on read & pulse resp_valid=1) -> IDLE.",
            "req_ready is high only in IDLE; sram_we_n must never be 0 simultaneously with sram_oe_n==0.",
        ],
    ),
    Blueprint(
        module_name="cache_2way_tag_ctrl",
        family="mem_ctrl",
        title="2-Way Set-Associative 16-Set Cache Tag & PLRU Controller",
        difficulty="hard",
        summary="Single-cycle lookup / registered update 2-way cache tag array (16 sets, 8-bit tag) with valid, dirty, true-LRU victim selection, hit/miss/evict outputs, and invalidate_all.",
        requirements=[
            "Ports: clk, rst, req_valid, req_write, req_invalidate, req_addr[11:0] (tag=req_addr[11:4], set=req_addr[3:0]), hit(out), hit_way(out), miss(out), evict_dirty(out), evict_addr[11:0](out), fill_way(out).",
            "On req_invalidate=1, clear all 16x2 valid/dirty/lru bits on posedge clk and suppress lookup outputs (hit=0, miss=0, evict_dirty=0).",
            "On req_valid && !req_invalidate: if way0 or way1 matches tag & valid, hit=1, hit_way=matching way, update LRU to point to the other way as victim, set dirty[set][way]|=req_write.",
            "On miss: miss=1, fill_way=lru[set], evict_dirty=valid[set][fill_way] && dirty[set][fill_way], evict_addr={tag[set][fill_way], set}. Allocate fill_way on posedge with valid=1, tag=req_tag, dirty=req_write, lru[set]=!fill_way.",
        ],
    ),
    Blueprint(
        module_name="ring_dma_desc_credit",
        family="mem_ctrl",
        title="DMA Descriptor Ring Pointer & Burst Credit Manager",
        difficulty="hard",
        summary="Manages producer/consumer ring pointers (depth 16) plus outstanding burst credit counter with wraparound arithmetic, full/empty, and abort-flush.",
        requirements=[
            "Ports: clk, rst, flush, prod_push, cons_pop, credit_alloc, credit_ret, max_credits[3:0], ring_empty(out), ring_full(out), head_ptr[3:0](out), tail_ptr[3:0](out), avail_credits[4:0](out), can_issue(out).",
            "Depth-16 ring uses 5-bit pointers (MSB wrap bit) so full/empty is exact; head_ptr/tail_ptr output lower 4 bits.",
            "Simultaneous prod_push & cons_pop keeps count unchanged when valid; ignore prod_push when ring_full && !cons_pop, ignore cons_pop when ring_empty.",
            "avail_credits resets to {1'b0, max_credits}; credit_alloc decrements (when >0), credit_ret increments (saturated at max_credits); simultaneous alloc+ret holds count. can_issue = !ring_empty && (avail_credits > 0).",
        ],
    ),
    Blueprint(
        module_name="rmw_byte_ecc_ctrl",
        family="mem_ctrl",
        title="Read-Modify-Write Byte-Strobe Memory Controller with RAW Stall",
        difficulty="hard",
        summary="Converts sub-word byte-masked writes into Read-Modify-Write sequences over a 1-cycle-latency 32-bit word RAM without losing back-to-back writes.",
        requirements=[
            "Host ports: clk, rst, cmd_valid, cmd_we, cmd_addr[5:0], cmd_wdata[31:0], cmd_be[3:0], cmd_ready(out), rdata_valid(out), rdata[31:0](out).",
            "External 64x32 synchronous RAM interface: mem_en(out), mem_we(out), mem_addr[5:0](out), mem_wdata[31:0](out), mem_rdata[31:0](in).",
            "Full-word write (cmd_be==4'hF) completes in 1 cycle with cmd_ready=1. Partial byte write (cmd_be != 4'hF && cmd_be != 4'h0) stalls cmd_ready=0 for 2 cycles: cycle 1 reads old word, cycle 2 writes merged bytes (new where be=1, old where be=0).",
            "Zero-strobe write (cmd_be==4'h0) is a no-op write completing in 1 cycle.",
        ],
    ),
    Blueprint(
        module_name="gray_cdc_ptr_sync",
        family="cdc_sync",
        title="Parameterized Gray-Code Pointer Synchronizer & Comparator",
        difficulty="hard",
        summary="5-bit binary-to-Gray converter, 2-FF synchronizer chain with sync reset, Gray-to-binary converter, and remote-pointer full/empty detector.",
        requirements=[
            "Ports: clk, rst, local_bin_ptr[4:0], remote_gray_in[4:0], local_gray_out[4:0](out reg), remote_bin_sync[4:0](out wire), fifo_empty(out wire), fifo_full(out wire).",
            "local_gray_out registers bin2gray(local_bin_ptr) on posedge clk.",
            "remote_gray_in passes through 2-stage flip-flop synchronizer (meta1, meta2) clocked on clk, resetting to 5'd0.",
            "Convert meta2 from Gray to binary combinationally onto remote_bin_sync. Compute fifo_empty = (local_bin_ptr == remote_bin_sync) and fifo_full = (local_bin_ptr[4] != remote_bin_sync[4]) && (local_bin_ptr[3:0] == remote_bin_sync[3:0]).",
        ],
    ),
    Blueprint(
        module_name="req_ack_pulse_sync",
        family="cdc_sync",
        title="4-Phase Handshake Pulse Synchronizer with Busy Guard",
        difficulty="hard",
        summary="Single-clock toggle-handshake synchronizer (2-FF forward + 2-FF ack feedback) preventing pulse loss or overrun across variable-delay toggle channels.",
        requirements=[
            "Ports: clk, rst, pulse_in, ack_in_tog, remote_req_tog, busy(out wire), tx_req_tog(out reg), rx_ack_tog(out reg), pulse_out(out reg).",
            "TX side: when pulse_in=1 and !busy, toggle tx_req_tog and hold busy=1 until 2-FF-synchronized ack_in_tog matches tx_req_tog.",
            "RX side: 2-FF synchronize remote_req_tog; when synchronized level differs from rx_ack_tog, emit 1-cycle pulse_out=1 and toggle rx_ack_tog.",
            "Testbench connects tx_req_tog->remote_req_tog and rx_ack_tog->ack_in_tog through 1..4 cycle variable delay shift registers and verifies zero dropped pulses when !busy.",
        ],
    ),
    Blueprint(
        module_name="power_reset_sequencer",
        family="cdc_sync",
        title="Multi-Rail Staged Power-On Reset & Fault Sequencer",
        difficulty="hard",
        summary="Releases 3 domain resets in strict programmable cycle delays after pwr_good & pll_lock go high, and immediately asserts all resets on fault.",
        requirements=[
            "Ports: clk, async_por_n (sync active-low input), pwr_good, pll_lock, fault_in, delay_cycles[3:0], rst_io_n(out reg), rst_phy_n(out reg), rst_core_n(out reg), seq_done(out wire).",
            "Wait for pwr_good && pll_lock (debounced 2 cycles), then wait delay_cycles and release rst_io_n=1, wait delay_cycles and release rst_phy_n=1, wait delay_cycles and release rst_core_n=1, asserting seq_done=1.",
            "If fault_in=1 or !pwr_good or !pll_lock or !async_por_n at any point, immediately assert rst_core_n=0, rst_phy_n=0, rst_io_n=0 on next posedge clk and return to WAIT_GOOD.",
        ],
    ),
    Blueprint(
        module_name="drr_2q_pkt_sched",
        family="pkt_sched",
        title="2-Queue Deficit Round-Robin (DRR) Packet Scheduler",
        difficulty="hard",
        summary="Work-conserving 2-queue DRR scheduler supporting variable packet lengths, quantum refill, deficit accumulation, and sticky empty-queue deficit zeroing.",
        requirements=[
            "Ports: clk, rst, quantum[7:0], q0_valid, q0_len[7:0], q1_valid, q1_len[7:0], out_ready, gnt_valid(out reg), gnt_qid(out reg), pop_q0(out wire), pop_q1(out wire).",
            "Maintain active pointer (0 or 1) and 9-bit deficit[0], deficit[1].",
            "On each cycle when out_ready=1: if selected queue is empty, zero its deficit and flip active pointer; else if q_len <= deficit, grant it (gnt_valid=1, gnt_qid=cur, pop_q=1) and subtract q_len; else add quantum (clamped to 9'd511) to deficit and flip pointer.",
            "Exact cycle timing documented in Behavioral Specification.",
        ],
    ),
    Blueprint(
        module_name="token_bucket_shaper",
        family="pkt_sched",
        title="Saturating Token-Bucket Traffic Shaper & Color Marker",
        difficulty="hard",
        summary="Cycle-accurate token bucket meter adding refill_rate tokens per cycle up to burst_cap, admitting/dropping variable-byte requests with zero overflow.",
        requirements=[
            "Ports: clk, rst, cfg_refill[7:0], cfg_burst[15:0], pkt_valid, pkt_bytes[11:0], pass_o(out reg), drop_o(out reg), tokens_o(out reg [15:0]).",
            "On every cycle after reset: compute refilled = min(cfg_burst, tokens + cfg_refill) using 17-bit intermediate width so overflow cannot wrap.",
            "If pkt_valid=1: compare refilled >= {4'd0, pkt_bytes}. If true, pass_o=1, drop_o=0, next tokens = refilled - pkt_bytes; else pass_o=0, drop_o=1, next tokens = refilled.",
            "If pkt_valid=0: pass_o=0, drop_o=0, next tokens = refilled.",
        ],
    ),
    Blueprint(
        module_name="axis_pkt_len_filter",
        family="pkt_sched",
        title="AXI4-Stream Packet Runt/Oversize Length Validator",
        difficulty="hard",
        summary="Streaming AXI4-Stream pass-through monitor counting exact frame byte length via tkeep popcount, annotating tlast beat with runt/oversize tuser error flag.",
        requirements=[
            "Ports: clk, rst, min_bytes[7:0], max_bytes[7:0], s_tvalid, s_tready(out), s_tdata[31:0], s_tkeep[3:0], s_tlast, m_tvalid(out reg), m_tready, m_tdata[31:0](out reg), m_tkeep[3:0](out reg), m_tlast(out reg), m_tuser_err(out reg), pkt_count(out reg [15:0]), err_count(out reg [15:0]).",
            "Single-stage elastic register slice with backpressure (s_tready = !m_tvalid || m_tready).",
            "Track running byte count across beats of a packet using popcount(s_tkeep). On s_tlast beat, compute total_bytes = running_bytes + popcount(s_tkeep), assert m_tuser_err = (total_bytes < min_bytes) || (total_bytes > max_bytes), increment pkt_count (and err_count if error), and reset running_bytes=0.",
        ],
    ),
    Blueprint(
        module_name="vc_credit_arbiter_4",
        family="pkt_sched",
        title="4-Virtual-Channel Credit-Based Flit Multiplexer",
        difficulty="hard",
        summary="4-VC round-robin flit arbiter gating requests on per-VC downstream credit counts (>0), decrementing on grant and incrementing on credit_ret[3:0].",
        requirements=[
            "Ports: clk, rst, init_credits[3:0], vc_req[3:0], vc_credit_ret[3:0], out_ready, vc_gnt[3:0](out reg), gnt_valid(out wire), gnt_vc[1:0](out wire), credit_empty[3:0](out wire).",
            "Each VC i maintains a 5-bit credit counter resetting to {1'b0, init_credits}.",
            "Eligible request mask is vc_req & ~credit_empty. Round-robin pointer advances past granted VC whenever a grant occurs.",
            "Simultaneous grant and credit_ret on the same VC leaves its credit unchanged; independent credit_ret increments up to 5'd31 (saturating).",
        ],
    ),
    Blueprint(
        module_name="hamming_secded_39_32",
        family="codec_ecc",
        title="(39,32) Hsiao SECDED ECC Encoder & Syndrome Decoder",
        difficulty="hard",
        summary="Registered (39,32) Single-Error-Correcting Double-Error-Detecting ECC encoder and decoder computing 7-bit parity/syndrome, correcting any 1-bit flip, and flagging 2-bit flips.",
        requirements=[
            "Ports: clk, rst, enc_valid, enc_data[31:0], enc_codeword[38:0](out reg), enc_out_valid(out reg), dec_valid, dec_codeword[38:0], dec_data[31:0](out reg), dec_out_valid(out reg), dec_ce(out reg), dec_ue(out reg).",
            "Define an explicit 7x32 parity check matrix with unique odd-weight columns (weight 3 or 5) for data bits [31:0], parity bits at [37:32], and overall even parity bit at [38].",
            "Decoder corrects any single-bit flip across all 39 codeword bits (dec_ce=1, dec_ue=0) and flags any 2-bit flip (dec_ue=1, dec_ce=0).",
            "Testbench sweeps all 39 single-bit error positions plus 2-bit error pairs.",
        ],
    ),
    Blueprint(
        module_name="prbs31_parallel_16b",
        family="codec_ecc",
        title="16-Bit Parallel PRBS-31 Scrambler & Descrambler",
        difficulty="hard",
        summary="16-bit/cycle unrolled PRBS-31 (x^31 + x^28 + 1) additive stream scrambler with seed load, enable, and bypass control.",
        requirements=[
            "Ports: clk, rst, seed_load, seed_val[30:0], en, bypass, data_in[15:0], data_out[15:0](out reg), valid_out(out reg), lfsr_state[30:0](out reg).",
            "When seed_load=1, load lfsr_state <= (seed_val == 31'd0) ? 31'h7FFF_FFFF : seed_val.",
            "When en=1 && !seed_load: unroll 16 steps of x^31 + x^28 + 1 combinationally to get next_lfsr[30:0] and prbs_word[15:0]; register data_out <= bypass ? data_in : (data_in ^ prbs_word), lfsr_state <= next_lfsr, valid_out <= 1.",
            "Testbench verifies bit-by-bit equivalence to a serial PRBS-31 reference model.",
        ],
    ),
    Blueprint(
        module_name="manchester_tx_enc",
        family="codec_ecc",
        title="2x-Oversampled Manchester Line Encoder",
        difficulty="hard",
        summary="Serializes 8-bit bytes MSB-first into IEEE 802.3 Manchester transitions (0->01, 1->10) under valid/ready handshaking gated by bit_tick_en.",
        requirements=[
            "Ports: clk, rst, tx_valid, tx_data[7:0], bit_tick_en, tx_ready(out wire), man_out(out reg), man_active(out reg).",
            "Each payload byte emits 8 data bits MSB-first (16 half-bit phases gated by bit_tick_en). Bit 0 encodes as (0 then 1), bit 1 encodes as (1 then 0).",
            "Idle line holds man_out=0, man_active=0. When tx_valid && tx_ready, latch byte and emit 8 bits across 16 bit_tick_en pulses with man_active=1.",
            "Back-to-back byte support: tx_ready asserts when idle or on the final half-bit phase when bit_tick_en=1.",
        ],
    ),
    Blueprint(
        module_name="gray_updown_load_cnt",
        family="codec_ecc",
        title="Loadable Up/Down Gray-Code Counter with Saturation & Wrap Mode",
        difficulty="hard",
        summary="8-bit Gray-code counter supporting synchronous binary load, up/down stepping, wrap vs saturate mode, and zero/max terminal count flags.",
        requirements=[
            "Ports: clk, rst, load_en, load_bin[7:0], step_en, dir_down, sat_mode, gray_o(out reg [7:0]), bin_o(out wire [7:0]), at_zero(out wire), at_max(out wire).",
            "gray_o always reflects exact Gray code of internal 8-bit binary counter with single-bit transitions on every non-saturating +/-1 step.",
            "In sat_mode=1, stepping up at 8'hFF holds 8'hFF and stepping down at 8'h00 holds 8'h00. In sat_mode=0, wraps mod 256.",
            "load_en has priority over step_en.",
        ],
    ),
    Blueprint(
        module_name="i2c_byte_master_fsm",
        family="serial_ctrl",
        title="I2C Single-Byte Master Controller (START, TX/RX, ACK, STOP)",
        difficulty="hard",
        summary="Deterministic I2C master byte engine generating START, 8-bit MSB-first write or read with ACK/NACK bit, and STOP across 4-phase SCL ticks.",
        requirements=[
            "Ports: clk, rst, clk_div[3:0], cmd_valid, cmd_start, cmd_stop, cmd_rw, cmd_tx_byte[7:0], cmd_ack_send, sda_in, cmd_ready(out), done_valid(out reg), rx_byte[7:0](out reg), ack_err(out reg), scl_o(out reg), sda_o(out reg), sda_oen(out reg).",
            "Each I2C bit executes 4 equal phases of (clk_div+1) cycles: phase 0 setup SDA while SCL=0, phase 1 SCL=1, phase 2 sample SDA while SCL=1, phase 3 SCL=0.",
            "If cmd_start=1, emit START (SDA 1->0 while SCL=1) before shifting 8 data bits + 1 ACK bit. If cmd_stop=1, emit STOP (SDA 0->1 while SCL=1) after ACK.",
            "ack_err captures sampled NACK (sda_in==1) during write 9th bit.",
        ],
    ),
    Blueprint(
        module_name="mdio_clause22_master",
        family="serial_ctrl",
        title="IEEE 802.3 Clause 22 MDIO Frame Master Controller",
        difficulty="hard",
        summary="Serializes 64-bit MDIO Clause 22 frames (32-bit preamble, ST=01, OP=01/10, PHYAD[4:0], REGAD[4:0], TA, DATA[15:0]) with tri-state MDIO turnaround.",
        requirements=[
            "Ports: clk, rst, div_half[3:0], req_valid, req_write, phy_addr[4:0], reg_addr[4:0], write_data[15:0], mdio_in, req_ready(out), resp_valid(out reg), read_data[15:0](out reg), mdc_o(out reg), mdio_o(out reg), mdio_oen(out reg).",
            "Drives 32 ones preamble, ST=2'b01, OP=(req_write?2'b01:2'b10), phy_addr, reg_addr, TA=(req_write?2'b10:2'bZZ), then 16 data bits MSB-first.",
            "On read, mdio_oen=0 during TA and 16 data bits, sampling mdio_in on rising mdc_o edge into read_data[15:0], pulsing resp_valid=1 on completion.",
        ],
    ),
    Blueprint(
        module_name="ps2_rx_frame_ctrl",
        family="serial_ctrl",
        title="PS/2 11-Bit Keyboard/Mouse Frame Receiver",
        difficulty="hard",
        summary="2-FF synchronizes and glitch-filters ps2_clk/ps2_data, shifts 11-bit frames (start=0, 8 data LSB-first, odd parity, stop=1), and flags frame/parity errors.",
        requirements=[
            "Ports: clk, rst, ps2_clk, ps2_data, rx_valid(out reg), rx_data[7:0](out reg), parity_err(out reg), frame_err(out reg).",
            "Synchronize ps2_clk with a 3-bit shift register (detect falling edge via history); synchronize ps2_data with 2 FFs.",
            "On bit 0 (start), verify data==0 (else frame_err=1 and stay idle). Shift bits 1..8 LSB-first. Bit 9 checks odd parity (^data_byte ^ parity_bit == 1). Bit 10 checks stop==1.",
            "Pulse rx_valid=1 for 1 cycle on bit 10 completion along with rx_data, parity_err, frame_err.",
        ],
    ),
    Blueprint(
        module_name="pwm_deadtime_doublebuf",
        family="timer_pwm",
        title="Double-Buffered Complementary PWM with Symmetric Dead-Time",
        difficulty="hard",
        summary="12-bit PWM counter with shadow period/duty registers updated only on period rollover, plus programmable dead-time preventing shoot-through on pwm_h/pwm_l.",
        requirements=[
            "Ports: clk, rst, en, cfg_valid, cfg_period[11:0], cfg_duty[11:0], cfg_deadtime[5:0], pwm_h(out reg), pwm_l(out reg), rollover(out wire).",
            "Shadow registers shadow_period and shadow_duty latch cfg_period/cfg_duty when cfg_valid=1, and transfer to active_period/active_duty on rollover or when !en.",
            "Raw ideal waveform raw_pwm = (cnt < active_duty) && en. Apply dead-time delay of cfg_deadtime cycles on rising edge of pwm_h and pwm_l so pwm_h & pwm_l are NEVER 1 simultaneously.",
        ],
    ),
    Blueprint(
        module_name="watchdog_window_ctrl",
        family="timer_pwm",
        title="Windowed Hardware Watchdog with Dual-Key Unlock Sequence",
        difficulty="hard",
        summary="16-bit down-counting windowed watchdog requiring ordered 0xA55A->0x5AA5 key writes before kick, catching early-window kicks and expiry faults.",
        requirements=[
            "Ports: clk, rst, cfg_load, cfg_reload[15:0], cfg_win_min[15:0], unlock_wr, unlock_key[15:0], kick_wr, wdt_rst_out(out reg), early_fault(out reg), unlocked(out reg), count_o(out reg [15:0]).",
            "Unlock FSM: LOCKED -> ARMED on unlock_wr && unlock_key==16'hA55A -> UNLOCKED on unlock_wr && unlock_key==16'h5AA5 (any wrong key returns to LOCKED).",
            "Only while UNLOCKED does kick_wr take effect: if count_o > cfg_win_min, assert early_fault=1 and wdt_rst_out=1; else reload count_o <= cfg_reload and return to LOCKED.",
            "Counter decrements each cycle when >0; reaching 0 triggers sticky wdt_rst_out=1 until rst=1.",
        ],
    ),
    Blueprint(
        module_name="raw_hazard_alu_pipe",
        family="hazard_pipe",
        title="3-Stage Pipelined Register-ALU with RAW Forwarding & Stall",
        difficulty="hard",
        summary="3-stage (ID -> EX -> WB) 16-bit ALU pipeline supporting 8 registers, explicit load-use stall bubble injection, EX-to-EX / WB-to-EX RAW forwarding, and branch flush.",
        requirements=[
            "Ports: clk, rst, in_valid, op[2:0] (0=ADD,1=SUB,2=AND,3=XOR,4=SATS_ADD,5=MEM_LOAD_EXT), rs1[2:0], rs2[2:0], rd[2:0], we, ext_load_data[15:0], flush, stall_o(out wire), wb_valid(out reg), wb_rd[2:0](out reg), wb_data[15:0](out reg).",
            "Maintain 8x16 register file written in WB (reg 0 hardwired to 0).",
            "Detect RAW dependency when EX stage has op==5 targeting rs1 or rs2 of ID -> assert stall_o=1 for 1 cycle and inject NOP into EX. Otherwise forward EX result or WB result to EX operands.",
            "SATS_ADD performs signed 16-bit saturating addition clamping to +32767 / -32768.",
        ],
    ),
    Blueprint(
        module_name="cam_4entry_prio_lut",
        family="hazard_pipe",
        title="4-Entry Synchronous CAM with Parallel Tag Match & Invalidate",
        difficulty="hard",
        summary="4-entry 16-bit-tag / 8-bit-payload CAM with single-cycle parallel lookup, lowest-index priority hit, write/update, and per-entry invalidate.",
        requirements=[
            "Ports: clk, rst, wr_en, wr_idx[1:0], wr_tag[15:0], wr_val[7:0], inv_en, inv_idx[1:0], lookup_tag[15:0], hit(out wire), hit_idx[1:0](out wire), hit_val[7:0](out wire), full(out wire).",
            "On lookup_tag, match across all 4 valid entries combinationally; lowest index (0 < 1 < 2 < 3) wins.",
            "On posedge clk: if inv_en, clear valid[inv_idx]; if wr_en, write entry[wr_idx] <= {1'b1, wr_tag, wr_val} (wr_en wins if wr_en && inv_en && wr_idx==inv_idx).",
            "full = &valid_bits.",
        ],
    ),
]


def _load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = dict(os.environ)
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _call_chat(
    *,
    provider: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 16384,
    temperature: float = 0.2,
    timeout_s: float = 60.0,
) -> tuple[str, dict[str, Any]]:
    global _LAST_BASETEN_TS
    if provider == "baseten":
        with _BASETEN_LOCK:
            wait = 4.2 - (time.monotonic() - _LAST_BASETEN_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_BASETEN_TS = time.monotonic()

    url = NEBIUS_URL if provider == "nebius" else BASETEN_URL
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "halo-rtl-synth/1.0",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    latency = round(time.monotonic() - t0, 2)
    msg = (raw.get("choices") or [{}])[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    usage = raw.get("usage") or {}
    meta = {
        "provider": provider,
        "model": model,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "latency_s": latency,
    }
    return content, meta


def _extract_json_block(text: str) -> Any:
    dec = json.JSONDecoder()
    m = re.search(r"```json\s*([\[{].*)", text, re.DOTALL)
    if m:
        obj, _ = dec.raw_decode(m.group(1))
        return obj
    idx = text.find("{")
    if idx != -1:
        obj, _ = dec.raw_decode(text[idx:])
        return obj
    raise ValueError("No JSON object/array found in response")


def _extract_code_block(text: str, module_hint: str | None = None) -> str:
    # Strip any markdown fence markers cleanly first, then extract exact module...endmodule.
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", "", text)
    if module_hint:
        pat = rf"(?:^[ \t]*`timescale[^\n]*\n)?[ \t]*module\s+{re.escape(module_hint)}\b.*?endmodule\b"
        m = re.search(pat, cleaned, re.DOTALL | re.MULTILINE)
        if m:
            return m.group(0).strip() + "\n"
    matches = re.findall(
        r"(?:^[ \t]*`timescale[^\n]*\n)?[ \t]*module\s+[A-Za-z_][A-Za-z0-9_]*\b.*?endmodule\b",
        cleaned,
        re.DOTALL | re.MULTILINE,
    )
    if matches:
        return max(matches, key=len).strip() + "\n"
    raise ValueError("No Verilog/SystemVerilog module...endmodule block found")


def _synthesize_stage1_gold(
    bp: Blueprint,
    *,
    provider: str,
    model: str,
    api_key: str,
    tools: Any,
    grounded_excerpt: str | None,
    usage_calls: list[dict[str, Any]],
) -> tuple[list[Port], list[str], str, str]:
    reqs = "\n".join(f"- {r}" for r in bp.requirements)
    ground_block = f"\nOpen hardware reference context:\n{grounded_excerpt[:1400]}\n" if grounded_excerpt else ""
    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a principal RTL designer. Output ONLY:\n"
                '1) One ```json``` object: {"ports": [{"name":..., "direction":"input|output", "width":int, "is_reg":bool}], "spec_bullets": ["..."]}\n'
                "2) One ```verilog``` block containing pure synthesizable Verilog-2001 `module "
                + bp.module_name
                + "`.\nRules: NO initial, NO #delay, NO $finish/$display, NO `timescale/`include, NO lint_off. "
                "Must pass `verilator --lint-only -Wall` (zero warnings, explicit bit widths!) and `yosys` (zero latches/loops/undriven)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Module: `{bp.module_name}` ({bp.title})\nSummary: {bp.summary}\nRequirements:\n{reqs}{ground_block}"
            ),
        },
    ]

    last_err = "stage1_unknown"
    for attempt in range(4):
        reply, umeta = _call_chat(provider=provider, api_key=api_key, model=model, messages=msgs)
        usage_calls.append({**umeta, "stage": 1, "attempt": attempt})
        try:
            meta_json = _extract_json_block(reply)
            gold_rtl = _extract_code_block(reply, module_hint=bp.module_name)
            ports = [
                Port(
                    name=str(p["name"]),
                    direction=str(p["direction"]),
                    width=int(p.get("width", 1)),
                    is_reg=bool(p.get("is_reg", False)),
                )
                for p in meta_json["ports"]
            ]
            spec_bullets = [str(b) for b in meta_json["spec_bullets"]]
            stub_rtl = build_stub_rtl(bp.module_name, ports)
        except Exception as exc:
            last_err = f"stage1_parse:{exc}"
            msgs.append({"role": "assistant", "content": reply})
            msgs.append(
                {
                    "role": "user",
                    "content": f"Parse error ({exc}). Return ONLY one ```json``` block and one ```verilog``` block.",
                }
            )
            continue

        hyg = check_rtl_hygiene(gold_rtl, bp.module_name)
        lint = run_verilator_lint(gold_rtl, bp.module_name, tools=tools)
        synth = run_yosys_synth(gold_rtl, bp.module_name, tools=tools)
        iv_err = _raw_dut_compile_diag(gold_rtl, bp.module_name, tools)
        if not hyg and lint.passed and synth.passed and not iv_err:
            return ports, spec_bullets, gold_rtl, stub_rtl

        diag_parts = []
        if hyg:
            diag_parts.append("HYGIENE: " + "; ".join(hyg))
        if not lint.passed:
            diag_parts.append(format_lint_observation(lint))
        if iv_err:
            diag_parts.append("IVERILOG COMPILE FAIL:\n" + iv_err[:600])
        if not synth.passed:
            diag_parts.append(format_synth_observation(synth))
            diag_parts.append("Yosys tail:\n" + synth.raw_output[-900:])
        last_err = "stage1_eda:" + " | ".join(diag_parts)
        msgs.append({"role": "assistant", "content": reply})
        msgs.append(
            {
                "role": "user",
                "content": (
                    "EDA check failed:\n" + "\n".join(diag_parts) + "\n"
                    "Fix the Verilog-2001 `gold_rtl` (and `ports` if needed) so Verilator -Wall and Yosys pass with ZERO warnings/latches. "
                    "Do NOT declare unused signals or wider registers whose upper bits are unused; use every bit of input ports or check them explicitly. "
                    "Return the corrected ```json``` and ```verilog``` blocks."
                ),
            }
        )
    raise RuntimeError(last_err)


def _raw_dut_compile_diag(gold_rtl: str, module_name: str, tools: Any) -> str:
    """Check raw iverilog -g2012 compilation of DUT alone so wire/reg procedural errors fail fast in Stage 1."""
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        dut = tp / f"{module_name}.v"
        vvp = tp / "dut.vvp"
        dut.write_text(gold_rtl, encoding="utf-8")
        proc = subprocess.run(
            [tools.iverilog, "-g2012", "-s", module_name, "-o", str(vvp), str(dut)],
            capture_output=True,
            text=True,
            timeout=20.0,
            cwd=tmp,
        )
        if proc.returncode == 0:
            return ""
        return (proc.stdout + "\n" + proc.stderr).strip()


def _raw_tb_compile_diag(gold_rtl: str, tb_sv: str, module_name: str, tools: Any) -> str:
    """Run raw iverilog compile preserving exact tb_<mod>.sv line numbers for generator self-repair."""
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        dut = tp / f"{module_name}.v"
        tb = tp / f"tb_{module_name}.sv"
        vvp = tp / "sim.vvp"
        dut.write_text(gold_rtl, encoding="utf-8")
        tb.write_text(tb_sv, encoding="utf-8")
        proc = subprocess.run(
            [tools.iverilog, "-g2012", "-s", f"tb_{module_name}", "-o", str(vvp), str(dut), str(tb)],
            capture_output=True,
            text=True,
            timeout=20.0,
            cwd=tmp,
        )
        return (proc.stdout + "\n" + proc.stderr).strip()


def _synthesize_stage2_tb(
    bp: Blueprint,
    *,
    ports: list[Port],
    spec_bullets: list[str],
    gold_rtl: str,
    stub_rtl: str,
    provider: str,
    model: str,
    api_key: str,
    tools: Any,
    usage_calls: list[dict[str, Any]],
) -> str:
    tb_name = f"tb_{bp.module_name}"
    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"You are a SystemVerilog verification engineer. Write ONE concise ```verilog``` block defining `{tb_name}` "
                f"to test `{bp.module_name}` under Icarus Verilog (`iverilog -g2012`).\n"
                "CONTRACT:\n"
                f"1. Top module `{tb_name}` instantiates `{bp.module_name} dut (...)` by named port connections.\n"
                "2. Keep testbench syntax simple Verilog-2001 compatible with Icarus: declare ALL `reg`, `integer`, `task` vars at module/task top (NEVER `for (int i=...)` or inline var declarations inside `begin..end`!).\n"
                "3. Run directed corner-case tests + >=150 cycles of LFSR randomized stimulus (>=100 checks).\n"
                "4. Drive inputs on negedge clk and check dut outputs against an exact golden reference model.\n"
                '5. On mismatch: increment `mismatches`, and if `mismatches <= 10` print `$display("MISMATCH cycle=%0d exp=%0h got=%0h", cycle, exp, got);`.\n'
                "6. End with EXACTLY one banner:\n"
                '   `if (mismatches == 0) $display("PASS total_cycles=%0d checks=%0d", total_cycles, checks);`\n'
                '   `else $display("FAIL mismatches=%0d total_cycles=%0d checks=%0d", mismatches, total_cycles, checks);`\n'
                "7. End with `$finish;` and keep total testbench under ~160 lines."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write `{tb_name}` matching this verified gold RTL (make sure `gold_rtl` passes 100% AND an all-zero output stub FAILS):\n"
                f"Spec:\n" + "\n".join(f"- {b}" for b in spec_bullets) + "\n\n"
                f"```verilog\n{gold_rtl}\n```"
            ),
        },
    ]

    last_err = "stage2_unknown"
    for attempt in range(4):
        reply, umeta = _call_chat(provider=provider, api_key=api_key, model=model, messages=msgs)
        usage_calls.append({**umeta, "stage": 2, "attempt": attempt})
        try:
            tb_sv = _extract_code_block(reply, module_hint=tb_name)
        except Exception as exc:
            last_err = f"stage2_parse:{exc}"
            msgs.append({"role": "assistant", "content": reply})
            msgs.append(
                {
                    "role": "user",
                    "content": f"Parse error ({exc}). Return ONLY one ```verilog``` block for `{tb_name}`.",
                }
            )
            continue

        gold_rep = verify_rtl(gold_rtl, tb_sv, bp.module_name, tools=tools)
        if not gold_rep.passed or gold_rep.sim.checks_run < 40:
            raw_comp = "" if gold_rep.sim.compiled else _raw_tb_compile_diag(gold_rtl, tb_sv, bp.module_name, tools)
            last_err = f"stage2_gold_fail:{format_sdpg_feedback(gold_rep)} | {raw_comp[:400]}"
            msgs.append({"role": "assistant", "content": reply})
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"Testbench failed on gold RTL:\n{format_sdpg_feedback(gold_rep)}\n"
                        f"Raw compile:\n{raw_comp[:1200]}\n"
                        f"Raw sim:\n{gold_rep.sim.raw_output[:1000]}\n"
                        f"Fix `{tb_name}` so iverilog -g2012 compiles cleanly, gold passes with >=40 checks, and PASS banner prints."
                    ),
                }
            )
            continue

        stub_rep = verify_rtl(stub_rtl, tb_sv, bp.module_name, tools=tools)
        if stub_rep.sim.passed or not stub_rep.sim.compiled:
            last_err = f"stage2_stub_invalid:compiled={stub_rep.sim.compiled},passed={stub_rep.sim.passed}"
            msgs.append({"role": "assistant", "content": reply})
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"Anti-tautology check failed against zero-output stub (compiled={stub_rep.sim.compiled}, passed={stub_rep.sim.passed}). "
                        f"Fix `{tb_name}` so all-zero stub compiles and FAILS checks!"
                    ),
                }
            )
            continue

        return tb_sv
    raise RuntimeError(last_err)


def _synthesize_stage3_buggy(
    bp: Blueprint,
    *,
    gold_rtl: str,
    tb_sv: str,
    provider: str,
    model: str,
    api_key: str,
    tools: Any,
    usage_calls: list[dict[str, Any]],
) -> tuple[str, tuple[str, ...]]:
    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Introduce ONE subtle, realistic RTL design bug (e.g., off-by-one counter/threshold, missing stall/backpressure condition, "
                "wrong reset value, inverted priority, or missing else branch latch) into the given Verilog-2001 module. "
                "It MUST still compile cleanly in iverilog and have the EXACT same module name and port list. "
                'Return ONE ```json``` object `{"bug_tags": ["..."]}` and ONE ```verilog``` block.'
            ),
        },
        {"role": "user", "content": f"```verilog\n{gold_rtl}\n```"},
    ]

    last_err = "stage3_unknown"
    for attempt in range(2):
        reply, umeta = _call_chat(provider=provider, api_key=api_key, model=model, messages=msgs)
        usage_calls.append({**umeta, "stage": 3, "attempt": attempt})
        try:
            buggy_rtl = _extract_code_block(reply, module_hint=bp.module_name)
            try:
                tags_obj = _extract_json_block(reply)
                bug_tags = tuple(
                    str(t) for t in (tags_obj.get("bug_tags") if isinstance(tags_obj, dict) else ["subtle_rtl_bug"])
                )
            except Exception:
                bug_tags = ("subtle_rtl_bug",)
        except Exception as exc:
            last_err = f"stage3_parse:{exc}"
            continue

        rep = verify_rtl(buggy_rtl, tb_sv, bp.module_name, tools=tools)
        if not rep.passed and rep.sim.compiled and format_sdpg_feedback(rep).strip():
            return buggy_rtl, bug_tags
        last_err = f"stage3_verify:passed={rep.passed},compiled={rep.sim.compiled}"
        msgs.append({"role": "assistant", "content": reply[:3000]})
        msgs.append(
            {
                "role": "user",
                "content": "The buggy RTL still passed or failed to compile! Introduce a functional bug that compiles and fails simulation.",
            }
        )

    raise RuntimeError(last_err)


def _synthesize_one(
    bp: Blueprint,
    *,
    provider: str,
    model: str,
    api_key: str,
    tools: Any,
    grounded_excerpt: str | None = None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], str]:
    usage_calls: list[dict[str, Any]] = []
    try:
        ports, spec_bullets, gold_rtl, stub_rtl = _synthesize_stage1_gold(
            bp,
            provider=provider,
            model=model,
            api_key=api_key,
            tools=tools,
            grounded_excerpt=grounded_excerpt,
            usage_calls=usage_calls,
        )
        tb_sv = _synthesize_stage2_tb(
            bp,
            ports=ports,
            spec_bullets=spec_bullets,
            gold_rtl=gold_rtl,
            stub_rtl=stub_rtl,
            provider=provider,
            model=model,
            api_key=api_key,
            tools=tools,
            usage_calls=usage_calls,
        )
        buggy_rtl, bug_tags = _synthesize_stage3_buggy(
            bp,
            gold_rtl=gold_rtl,
            tb_sv=tb_sv,
            provider=provider,
            model=model,
            api_key=api_key,
            tools=tools,
            usage_calls=usage_calls,
        )
    except Exception as exc:
        return None, usage_calls, str(exc)

    gold_rep = verify_rtl(gold_rtl, tb_sv, bp.module_name, tools=tools)
    params = {"blueprint": bp.module_name, "checks": gold_rep.sim.checks_run, "cells": gold_rep.synth.total_cells}

    design_prompt = build_prompt(
        title=bp.title,
        module_name=bp.module_name,
        mode="design_from_spec",
        ports=ports,
        spec_bullets=spec_bullets,
        starter_code=stub_rtl,
    )
    design_task = RTLTask(
        task_id=f"synth_{provider}_{bp.family}_{bp.module_name}_design",
        family=bp.family,
        mode="design_from_spec",
        difficulty=bp.difficulty,
        split="train_synth",
        module_name=bp.module_name,
        params=params,
        prompt=design_prompt,
        starter_code=stub_rtl,
        testbench_sv=tb_sv,
        gold_rtl=gold_rtl,
        spec_hash=compute_spec_hash(bp.family, "design_from_spec", params, ()),
        bug_tags=(),
    )

    records: list[dict[str, Any]] = []
    d_rec = design_task.to_record()
    d_rec["provenance"] = {
        "provider": provider,
        "model": model,
        "license": "Apache-2.0",
        "source_type": "firecrawl_grounded" if grounded_excerpt else "clean_room_synth",
        "eda_verified": {
            "verilator_clean": True,
            "iverilog_checks": gold_rep.sim.checks_run,
            "iverilog_cycles": gold_rep.sim.total_cycles,
            "yosys_cells": gold_rep.synth.total_cells,
            "yosys_ffs": gold_rep.synth.ff_cells,
            "starter_passed": False,
        },
    }
    records.append(d_rec)

    dbg_mod = f"{bp.module_name}_dbg"
    dbg_gold = re.sub(rf"\bmodule\s+{re.escape(bp.module_name)}\b", f"module {dbg_mod}", gold_rtl, count=1)
    dbg_bug = re.sub(rf"\bmodule\s+{re.escape(bp.module_name)}\b", f"module {dbg_mod}", buggy_rtl, count=1)
    dbg_tb = re.sub(rf"\btb_{re.escape(bp.module_name)}\b", f"tb_{dbg_mod}", tb_sv)
    dbg_tb = re.sub(rf"\b{re.escape(bp.module_name)}\s+dut\b", f"{dbg_mod} dut", dbg_tb)
    dbg_gold_rep = verify_rtl(dbg_gold, dbg_tb, dbg_mod, tools=tools)
    dbg_bug_rep = verify_rtl(dbg_bug, dbg_tb, dbg_mod, tools=tools)

    if dbg_gold_rep.passed and not dbg_bug_rep.passed and format_sdpg_feedback(dbg_bug_rep).strip():
        debug_prompt = build_prompt(
            title=bp.title,
            module_name=dbg_mod,
            mode="debug_repair",
            ports=ports,
            spec_bullets=spec_bullets,
            starter_code=dbg_bug,
        )
        debug_task = RTLTask(
            task_id=f"synth_{provider}_{bp.family}_{bp.module_name}_debug",
            family=bp.family,
            mode="debug_repair",
            difficulty=bp.difficulty,
            split="train_synth",
            module_name=dbg_mod,
            params={**params, "variant": "debug"},
            prompt=debug_prompt,
            starter_code=dbg_bug,
            testbench_sv=dbg_tb,
            gold_rtl=dbg_gold,
            spec_hash=compute_spec_hash(bp.family, "debug_repair", {**params, "variant": "debug"}, bug_tags),
            bug_tags=bug_tags,
        )
        b_rec = debug_task.to_record()
        b_rec["provenance"] = {
            "provider": provider,
            "model": model,
            "license": "Apache-2.0",
            "source_type": "firecrawl_grounded" if grounded_excerpt else "clean_room_synth",
            "eda_verified": {
                "verilator_clean": True,
                "iverilog_checks": dbg_gold_rep.sim.checks_run,
                "iverilog_cycles": dbg_gold_rep.sim.total_cycles,
                "yosys_cells": dbg_gold_rep.synth.total_cells,
                "yosys_ffs": dbg_gold_rep.synth.ff_cells,
                "starter_passed": False,
            },
        }
        records.append(b_rec)

    return records, usage_calls, "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize & EDA-verify clean-room hard RTL tasks via Nebius & Baseten"
    )
    parser.add_argument("--env-file", type=Path, default=HALO_RTL_ROOT.parent.parent / ".env")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "synth_train_hard.jsonl")
    parser.add_argument("--ledger", type=Path, default=Path(__file__).resolve().parent / "synth_usage_ledger.json")
    parser.add_argument(
        "--heldout",
        type=Path,
        nargs="+",
        default=[
            HALO_RTL_ROOT / "datasets" / "eval.jsonl",
            HALO_RTL_ROOT / "datasets" / "ood_family.jsonl",
        ],
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap blueprints to run")
    parser.add_argument("--start-idx", type=int, default=0, help="Start blueprint index")
    parser.add_argument("--workers", type=int, default=4, help="Parallel blueprint workers")
    parser.add_argument("--providers", nargs="+", choices=["nebius", "baseten"], default=["nebius", "baseten"])
    parser.add_argument("--append", action="store_true", help="Append to existing --out instead of overwriting")
    parser.add_argument("--grounding-jsonl", type=Path, default=None, help="Optional Firecrawl grounding corpus JSONL")
    args = parser.parse_args(argv)

    env = _load_env(args.env_file)
    for p in args.providers:
        k = "NEBIUS_API_KEY" if p == "nebius" else "BASETEN_API_KEY"
        if not env.get(k):
            raise SystemExit(f"Missing {k} in {args.env_file}")

    tools = resolve_eda_tools()
    heldout_rows: list[dict[str, Any]] = []
    for hp in args.heldout:
        if hp.exists():
            heldout_rows.extend(load_jsonl(hp))

    grounding_by_kw: list[dict[str, Any]] = []
    if args.grounding_jsonl and args.grounding_jsonl.exists():
        grounding_by_kw = load_jsonl(args.grounding_jsonl)

    selected = BLUEPRINTS[args.start_idx :]
    if args.limit is not None:
        selected = selected[: args.limit]

    accepted: list[dict[str, Any]] = []
    seen_modules: set[str] = set()
    if args.append and args.out.exists():
        accepted = load_jsonl(args.out)
        seen_modules = {r["module_name"].lower() for r in accepted}

    jobs: list[tuple[int, Blueprint, str, str, str, str | None]] = []
    for idx, bp in enumerate(selected):
        if bp.module_name.lower() in seen_modules:
            _log(f"[skip] {bp.module_name} already in {args.out}")
            continue
        provider = args.providers[idx % len(args.providers)]
        model_list = DEFAULT_ENDPOINTS[provider]
        model = model_list[(idx // len(args.providers)) % len(model_list)]
        api_key = env["NEBIUS_API_KEY"] if provider == "nebius" else env["BASETEN_API_KEY"]
        excerpt = None
        for g in grounding_by_kw:
            txt = (g.get("title", "") + " " + g.get("markdown", "")).lower()
            if bp.family.split("_")[0] in txt or bp.module_name.split("_")[0] in txt:
                excerpt = g.get("markdown", "")[:1400]
                break
        jobs.append((idx, bp, provider, model, api_key, excerpt))

    ledger_events: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    write_lock = threading.Lock()

    def _run_job(job: tuple[int, Blueprint, str, str, str, str | None]) -> None:
        idx, bp, provider, model, api_key, excerpt = job
        _log(f"[start {idx + 1}/{len(selected)}] {bp.module_name} ({bp.family}) via {provider}:{model}")
        cand, calls, status = _synthesize_one(
            bp, provider=provider, model=model, api_key=api_key, tools=tools, grounded_excerpt=excerpt
        )
        with write_lock:
            ledger_events.append(
                {
                    "module_name": bp.module_name,
                    "family": bp.family,
                    "provider": provider,
                    "model": model,
                    "status": status,
                    "calls": calls,
                }
            )
            if cand is None:
                _log(f"  [fail] {bp.module_name} -> {status[:180]}")
                failures.append(
                    {"module_name": bp.module_name, "provider": provider, "model": model, "reason": status[:400]}
                )
                return

            audit = audit_contamination(cand, heldout_rows + accepted)
            if not audit["clean"]:
                _log(f"  [reject contamination] {bp.module_name}")
                failures.append({"module_name": bp.module_name, "reason": "contamination_reject", "audit": audit})
                return

            accepted.extend(cand)
            seen_modules.update(r["module_name"].lower() for r in cand)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as fh:
                for r in accepted:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            _log(
                f"  [ok] {bp.module_name} -> +{len(cand)} rows "
                f"(checks={cand[0]['provenance']['eda_verified']['iverilog_checks']}, "
                f"cells={cand[0]['provenance']['eda_verified']['yosys_cells']})"
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    totals: dict[str, dict[str, int]] = {}
    for ev in ledger_events:
        for c in ev["calls"]:
            key = f"{c['provider']}:{c['model']}"
            t = totals.setdefault(key, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            t["requests"] += 1
            t["prompt_tokens"] += c["prompt_tokens"]
            t["completion_tokens"] += c["completion_tokens"]
            t["total_tokens"] += c["total_tokens"]

    ledger_payload = {
        "total_accepted_rows": len(accepted),
        "failures_count": len(failures),
        "usage_by_model": totals,
        "events": ledger_events,
        "failures": failures,
    }
    args.ledger.write_text(json.dumps(ledger_payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Done: {len(accepted)} accepted rows in {args.out}, {len(failures)} failed. Ledger -> {args.ledger}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
