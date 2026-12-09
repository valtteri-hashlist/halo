# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Frontier-Hard clean-room RTL synthesis targeting Gemma-4-26B failure clusters.

Targets 5 brand-new disjoint hardware families (~120 tasks total) attacking the exact
residual failure modes observed on gemma4-v4-turn-causal-324-ckpt40-med-16k:
  1. `bit_serial_engine`: cycle-accurate serial framing, edge capture & bit alignment
  2. `pipe_arith_unit`: multi-stage signed arithmetic width/saturation & stall alignment
  3. `elastic_reg_slice`: registered ready/backpressure & simultaneous fill/drain corners
  4. `lock_credit_arb`: registered lock-mask, burst-quantum, aging & credit arbitration
  5. `proto_bridge_ctrl`: multi-phase split/retry & toggle handshake protocol bridges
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

FRONTIER_V3_BLUEPRINTS: list[base_synth.Blueprint] = [
    # --- bit_serial_engine (9 blueprints) ---
    base_synth.Blueprint(
        module_name="manchester_biphase_enc_fsm",
        family="bit_serial_engine",
        title="Manchester IEEE-802.3 Bi-Phase Serial Encoder FSM",
        difficulty="hard",
        summary="Accepts 8-bit parallel byte on tx_valid && tx_ready, shifts LSB-first over 8 bit slots with 2 half-bit phases each (bit 0 -> 1 then 0, bit 1 -> 0 then 1), holding line idle=1 outside active frames.",
        requirements=[
            "Ports: clk, rst, half_div[3:0], tx_valid, tx_byte[7:0], tx_ready(out wire), man_out(out reg), man_active(out reg).",
            "Each half-bit lasts (half_div + 1) cycles; man_out updates strictly on flop edges with zero combinational glitches.",
            "Back-to-back bytes start immediately on the next cycle without inserting idle cycles when tx_valid is high on the final half-bit.",
        ],
    ),
    base_synth.Blueprint(
        module_name="manchester_edge_decoder_fsm",
        family="bit_serial_engine",
        title="Oversampled 8x Manchester Serial Decoder & Parity Validator",
        difficulty="hard",
        summary="Samples oversampled serial stream rx_in at 8x bit clock, locks onto start transition, validates mid-bit Manchester transitions across 8 data bits + odd parity bit, and emits rx_valid/rx_data or rx_err.",
        requirements=[
            "Ports: clk, rst, rx_in, rx_valid(out reg), rx_data(out reg [7:0]), rx_err(out reg).",
            "rx_valid and rx_err are mutually exclusive 1-cycle pulses at end of frame.",
            "Detects missing mid-bit transition (coding violation) and sets rx_err=1 cleanly before returning to IDLE.",
        ],
    ),
    base_synth.Blueprint(
        module_name="hdlc_bit_stuffer_fsm",
        family="bit_serial_engine",
        title="HDLC Zero-Bit Stuffer with Flag Delimiter Inserter",
        difficulty="hard",
        summary="Wraps incoming bit stream (in_valid, in_bit, in_last) with 0x7E framing flags and inserts a 0 bit immediately after any five consecutive 1 bits in the payload while stalling in_ready.",
        requirements=[
            "Ports: clk, rst, in_valid, in_bit, in_last, in_ready(out wire), out_valid(out reg), out_bit(out reg), out_ready, out_frame_end(out reg).",
            "Backpressures in_ready=0 while emitting opening flag, stuffed zero bit, or closing flag 0x7E.",
            "Resets consecutive-ones counter when emitting opening flag or stuffed zero; handles 1-bit payloads cleanly.",
        ],
    ),
    base_synth.Blueprint(
        module_name="hdlc_bit_destuffer_fsm",
        family="bit_serial_engine",
        title="HDLC Bit Destuffer, Flag Detector & Abort Monitor",
        difficulty="hard",
        summary="Detects 01111110 (0x7E) frame boundaries, strips stuffed zeros after five consecutive payload ones, and flags frame_abort on seven consecutive ones.",
        requirements=[
            "Ports: clk, rst, bit_valid, bit_in, sof_pulse(out reg), data_valid(out reg), data_bit(out reg), eof_pulse(out reg), abort_pulse(out reg).",
            "A single 0x7E between frames terminates the previous frame (eof_pulse) and opens the next (sof_pulse) without dropping the closing flag.",
            "All outputs are registered 1-cycle pulses with zero combinational paths from bit_in.",
        ],
    ),
    base_synth.Blueprint(
        module_name="i2s_tx_word_serializer",
        family="bit_serial_engine",
        title="I2S Stereo 16-Bit Serializer with BCLK/LRCLK Edge Alignment",
        difficulty="hard",
        summary="Serializes 16-bit left/right sample pairs onto sd_out MSB-first with 1-BCLK I2S delay after lrclk transitions, driving bclk from programmable divider.",
        requirements=[
            "Ports: clk, rst, div_half[3:0], sample_valid, left_ch[15:0], right_ch[15:0], sample_ready(out wire), bclk(out reg), lrclk(out reg), sd_out(out reg).",
            "Data updates on falling edge of bclk and shifts across 16 left + 16 right slots continuously.",
            "If sample_valid is low at frame boundary, shifts zeros cleanly until next accepted sample pair.",
        ],
    ),
    base_synth.Blueprint(
        module_name="jtag_tap_ir_dr_fsm",
        family="bit_serial_engine",
        title="IEEE 1149.1 16-State JTAG TAP Controller & 8-Bit IR/DR Shifter",
        difficulty="hard",
        summary="Implements standard 16-state JTAG TAP state machine sampled on tck_rise_en pulse with tms/tdi inputs, capturing IR=8'h55 or user DR_in[7:0] and updating DR_out on UPDATE_DR.",
        requirements=[
            "Ports: clk, rst, tck_rise_en, tck_fall_en, tms, tdi, dr_capture_val[7:0], tap_state(out reg [3:0]), tdo(out reg), tdo_en(out reg), dr_updated(out reg [7:0]), update_pulse(out reg).",
            "5 consecutive tms=1 transitions always reach TEST_LOGIC_RESET regardless of prior state.",
            "tdo updates strictly on tck_fall_en while TAP state transitions and tdi/tms sampling occur strictly on tck_rise_en.",
        ],
    ),
    base_synth.Blueprint(
        module_name="onewire_slot_master_fsm",
        family="bit_serial_engine",
        title="1-Wire Reset/Presence & Read-Write Bit-Slot Master FSM",
        difficulty="hard",
        summary="Drives open-drain bus (dq_oe, dq_out, dq_in) through programmable reset pulse + presence sample or 1-bit write-0/write-1/read slot timing.",
        requirements=[
            "Ports: clk, rst, cmd_valid, cmd_op[1:0], cmd_ready(out wire), dq_in, dq_oe(out reg), dq_out(out reg), resp_valid(out reg), resp_bit(out reg), presence_ok(out reg).",
            "cmd_op: 2'd0=reset+presence, 2'd1=write0, 2'd2=write1, 2'd3=read_slot; never drives dq_out=1 actively (open-drain dq_oe=0 for release).",
            "Samples presence_ok or resp_bit at exact deterministic tick offset inside the slot window.",
        ],
    ),
    base_synth.Blueprint(
        module_name="qspi_cmd_addr_dummy_fsm",
        family="bit_serial_engine",
        title="QSPI Flash 1-4-4 Command-Address-Dummy-Data Phase Sequencer",
        difficulty="hard",
        summary="Executes flash read command: 8 single-line command bits on io0, 6 quad-nibble address cycles (24-bit), N dummy wait cycles (tri-stated io_oe=0), and M quad-nibble read capture beats.",
        requirements=[
            "Ports: clk, rst, start, cmd[7:0], addr[23:0], dummy_cyc[3:0], rd_nibbles[4:0], busy(out reg), cs_n(out reg), sck(out reg), io_oe(out reg [3:0]), io_out(out reg [3:0]), io_in[3:0], rdata_valid(out reg), rdata_byte(out reg [7:0]).",
            "cs_n asserts 1 cycle before first sck rising edge and deasserts 1 cycle after final sck falling edge.",
            "Packs pairs of captured quad nibbles MSB-nibble first into rdata_byte with 1-cycle rdata_valid pulse.",
        ],
    ),
    base_synth.Blueprint(
        module_name="uart_autobaud_55_framer",
        family="bit_serial_engine",
        title="UART 0x55 Sync Autobaud Measurer & 8N1 Frame Extractor",
        difficulty="hard",
        summary="Locks onto alternating 0x55 sync byte edges on rx_in to measure bit period clks_per_bit[11:0], asserts baud_locked=1, then decodes subsequent 8N1 UART frames with framing error check.",
        requirements=[
            "Ports: clk, rst, retrain, rx_in, baud_locked(out reg), measured_div(out reg [11:0]), rx_valid(out reg), rx_data(out reg [7:0]), frame_err(out reg).",
            "Averages the 8 alternating bit widths in the 0x55 sync byte before locking baud_locked=1.",
            "retrain=1 returns FSM cleanly to SYNC_WAIT and clears baud_locked on the next clock edge.",
        ],
    ),
    # --- pipe_arith_unit (9 blueprints) ---
    base_synth.Blueprint(
        module_name="complex_mul_q15_round_sat",
        family="pipe_arith_unit",
        title="4-Stage Pipelined Q1.15 Signed Complex Multiplier with Convergent Rounding",
        difficulty="hard",
        summary="Computes (ar + j*ai) * (br + j*bi) in Q1.15 signed arithmetic across 4 pipeline stages with valid_in/ce_stall flow control, convergent half-to-even rounding, and symmetric saturation to [-32768, +32767].",
        requirements=[
            "Ports: clk, rst, stall, in_valid, ar[15:0](signed), ai[15:0](signed), br[15:0](signed), bi[15:0](signed), out_valid(out reg), pr(out reg signed [15:0]), pi(out reg signed [15:0]), sat_flag(out reg).",
            "When stall=1, all pipeline registers freeze bit-for-bit without advancing valid bits or dropping data.",
            "Explicit signed 34-bit intermediate sums avoid Q1.15 * Q1.15 (-32768 * -32768) overflow before convergent round and clamp.",
        ],
    ),
    base_synth.Blueprint(
        module_name="cordic_vec_mag_phase_pipe",
        family="pipe_arith_unit",
        title="4-Stage Pipelined Signed CORDIC Vectoring Magnitude & Quadrant Step Unit",
        difficulty="hard",
        summary="Maps signed 16-bit (x_in, y_in) into the first quadrant in stage 0 and executes 3 pipelined CORDIC micro-rotation stages (k=0,1,2) with full valid/flush pipeline control.",
        requirements=[
            "Ports: clk, rst, flush, valid_in, x_in[15:0](signed), y_in[15:0](signed), valid_out(out reg), x_out(out reg signed [17:0]), y_out(out reg signed [17:0]), z_angle(out reg signed [15:0]), quad_orig(out reg [1:0]).",
            "flush=1 synchronously clears valid bits in all 4 stages in 1 clock cycle.",
            "Uses arithmetic right shift ($signed(...) >>> k) and explicit width extension so zero Verilator width warnings occur.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dot4_wsum_clip_pipe",
        family="pipe_arith_unit",
        title="3-Stage Pipelined 4-Lane Signed Dot-Product Accumulator with Clear & Clip",
        difficulty="hard",
        summary="Computes sum_{i=0..3}(a_i * w_i) in stage 1 (signed 8x8), adder tree in stage 2 (signed 18-bit), and accumulates into a 24-bit saturating accumulator in stage 3 aligned with pipelined clear_acc.",
        requirements=[
            "Ports: clk, rst, clear_acc, valid_in, stall, a0[7:0], a1[7:0], a2[7:0], a3[7:0], w0[7:0], w1[7:0], w2[7:0], w3[7:0], valid_out(out reg), acc_out(out reg signed [23:0]), ovf_clip(out reg).",
            "clear_acc travels in lockstep with the data pipeline stages so clearing starts fresh on the exact tagged input vector.",
            "Symmetric saturation clamps accumulator to [+8388607, -8388608] and pulses ovf_clip on clamp.",
        ],
    ),
    base_synth.Blueprint(
        module_name="block_exp_norm_rounder",
        family="pipe_arith_unit",
        title="3-Stage Pipelined Signed Fixed-Point Leading-Sign Normalizer & Rounder",
        difficulty="hard",
        summary="Detects redundant sign bits on 32-bit signed input in stage 1, barrel-shifts left into normalized Q1.15 mantissa with exponent shift count in stage 2, and applies convergent rounding + saturation in stage 3.",
        requirements=[
            "Ports: clk, rst, valid_in, ready_out(out wire), ready_in, data_in[31:0](signed), valid_out(out reg), mant_out(out reg signed [15:0]), exp_shift(out reg [4:0]), is_zero(out reg).",
            "Valid/ready backpressure stalls upstream via ready_out = !pipe_full || ready_in without losing or duplicating tokens.",
            "Zero input yields is_zero=1, mant_out=0, exp_shift=0 deterministically.",
        ],
    ),
    base_synth.Blueprint(
        module_name="cic_decim3_pipe_ctrl",
        family="pipe_arith_unit",
        title="3-Stage Cascaded CIC Integrator-Decimator with Valid/Ready Comb Stage",
        difficulty="hard",
        summary="Implements 2-order 24-bit modulo-wrap CIC integrators at input rate, programmable decimation counter R (1..16), and 2-order comb stage at output rate with full valid/ready backpressure.",
        requirements=[
            "Ports: clk, rst, decim_r[3:0], s_valid, s_data[15:0](signed), s_ready(out wire), m_valid(out reg), m_data(out reg signed [23:0]), m_ready.",
            "Never corrupts modulo-wrap comb difference when m_valid && !m_ready stalls the output interface.",
            "s_ready stalls cleanly whenever a newly decimated sample is pending comb drain.",
        ],
    ),
    base_synth.Blueprint(
        module_name="horner_poly_q12_pipe",
        family="pipe_arith_unit",
        title="3-Stage Pipelined Q4.12 Quadratic Horner Evaluator ((c2*x + c1)*x + c0)",
        difficulty="hard",
        summary="Evaluates signed Q4.12 polynomial p(x) = ((c2*x) + c1)*x + c0 across 3 balanced pipeline stages carrying coefficients (c0, c1, c2) forward in lockstep registers with saturation flags.",
        requirements=[
            "Ports: clk, rst, valid_in, ce, x_in[15:0](signed), c0[15:0](signed), c1[15:0](signed), c2[15:0](signed), valid_out(out reg), y_out(out reg signed [15:0]), sat_any(out reg).",
            "Q4.12 multiplication shifts signed 32-bit product arithmetically right by 12 after adding round bias (1 << 11).",
            "ce=0 freezes every stage including carried c0/c1 registers cleanly.",
        ],
    ),
    base_synth.Blueprint(
        module_name="radix2_butterfly_sat_pipe",
        family="pipe_arith_unit",
        title="4-Stage Pipelined Radix-2 DIT Butterfly with Scaling & Clamping",
        difficulty="hard",
        summary="Computes complex DIT outputs Y0 = (A + W*B)/2 and Y1 = (A - W*B)/2 in Q1.15 across 4 pipeline stages with optional div2_en scaling and signed saturation flags.",
        requirements=[
            "Ports: clk, rst, stall, valid_in, div2_en, ar[15:0](signed), ai[15:0](signed), br[15:0](signed), bi[15:0](signed), wr[15:0](signed), wi[15:0](signed), valid_out(out reg), y0r(out reg signed [15:0]), y0i(out reg signed [15:0]), y1r(out reg signed [15:0]), y1i(out reg signed [15:0]), sat_out(out reg).",
            "Supports flush-free backpressure via stall=1 preserving full 4-stage pipeline alignment.",
            "All multiplications and add/sub expansions use explicit 18-bit/34-bit signed nets with zero truncation warnings.",
        ],
    ),
    base_synth.Blueprint(
        module_name="nr_recip_step_pipe",
        family="pipe_arith_unit",
        title="3-Stage Pipelined Q2.14 Newton-Raphson Reciprocal Iteration x*(2 - d*x)",
        difficulty="hard",
        summary="Refines initial seed x0 for normalized unsigned Q2.14 divisor d in [0.5, 1.0) through 2 pipelined Newton-Raphson stages to output Q2.14 1/d with flush and overflow clamp.",
        requirements=[
            "Ports: clk, rst, flush, valid_in, d_q14[15:0], x0_q14[15:0], valid_out(out reg), x_out_q14(out reg [15:0]), err_zero_div(out reg).",
            "Stage 1 computes err1 = (2<<14) - ((d*x0)>>14) and registers x1; stage 2 computes second refinement step and clamps to 16'hFFFF.",
            "d_q14==0 propagates err_zero_div=1 cleanly aligned with valid_out.",
        ],
    ),
    base_synth.Blueprint(
        module_name="ema_popcnt_window_pipe",
        family="pipe_arith_unit",
        title="3-Stage Pipelined 32-Bit Popcount + Exponential Moving Average Filter",
        difficulty="hard",
        summary="Stage 1 computes parallel 32-bit Hamming weight (0..32) into Q6.10, stage 2 computes alpha*(sample - prev), and stage 3 updates Q6.10 EMA register with per-token reset_avg.",
        requirements=[
            "Ports: clk, rst, valid_in, reset_avg, alpha_q8[7:0], word_in[31:0], valid_out(out reg), pop_out(out reg [5:0]), ema_q10(out reg [15:0]).",
            "When reset_avg is asserted for a token, stage 3 initializes ema_q10 directly to {pop_stage2, 10'd0} on that aligned cycle.",
            "Strictly zero Verilator width/sign warnings across Q6.10 and Q0.8 fixed-point products.",
        ],
    ),
    # --- elastic_reg_slice (9 blueprints) ---
    base_synth.Blueprint(
        module_name="reg_pingpong_elastic_slice",
        family="elastic_reg_slice",
        title="Full-Registered Dual-Entry Ping-Pong Elastic Pipeline Slice",
        difficulty="hard",
        summary="2-entry elastic buffer where BOTH s_ready and m_valid come strictly from flip-flops (zero combinational feedthrough from m_ready to s_ready or s_valid to m_valid), sustaining 100% throughput.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[31:0], s_last, s_ready(out reg), m_valid(out reg), m_data(out reg [31:0]), m_last(out reg), m_ready.",
            "s_ready MUST be driven by a registered flop reflecting <=1 occupied slot on the next cycle with zero combinational dependency on m_ready.",
            "Maintains strict FIFO order across simultaneous fill, simultaneous drain, and full-stall transitions.",
        ],
    ),
    base_synth.Blueprint(
        module_name="cut_through_2stage_slice",
        family="elastic_reg_slice",
        title="2-Stage Forward+Backward Registered Cut-Through Timing-Closure Slice",
        difficulty="hard",
        summary="Combines a forward-registered stage and a backward skid stage so every input/output control pin (s_ready, m_valid, m_data) is strictly flop-driven while keeping 1 beat/cycle bandwidth.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[31:0], s_keep[3:0], s_last, s_ready(out reg), m_valid(out reg), m_data(out reg [31:0]), m_keep(out reg [3:0]), m_last(out reg), m_ready.",
            "Zero combinational paths from s_valid to m_valid OR from m_ready to s_ready.",
            "Handles back-to-back m_ready single-cycle stalls without dropping or reordering any beat.",
        ],
    ),
    base_synth.Blueprint(
        module_name="bypass_spill_sideband_slice",
        family="elastic_reg_slice",
        title="Configurable Bypass/Spill Elastic Slice with Sideband User/Keep/Last",
        difficulty="hard",
        summary="Operates as a zero-cycle bypass when bypass_en=1 and spill buffer is empty, or as a registered spill skid stage when backpressured, supporting dynamic mode switching between packets.",
        requirements=[
            "Ports: clk, rst, bypass_en, s_valid, s_data[31:0], s_user[3:0], s_last, s_ready(out wire), m_valid(out wire), m_data(out wire [31:0]), m_user(out wire [3:0]), m_last(out wire), m_ready.",
            "When spill register is occupied, drains spill register ahead of new s_valid inputs regardless of bypass_en.",
            "Never glitches or loses sideband s_user/s_last on simultaneous fill and drain.",
        ],
    ),
    base_synth.Blueprint(
        module_name="downsize_64to32_elastic_slice",
        family="elastic_reg_slice",
        title="64-to-32 Registered Downsizing Elastic Gearbox with tkeep/tlast",
        difficulty="hard",
        summary="Unpacks 64-bit little-endian input beats (s_data[63:0], s_keep[7:0], s_last) into 1 or 2 32-bit output beats; suppresses empty upper half if s_keep[7:4]==4'b0000 while forwarding m_last on final non-empty beat.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[63:0], s_keep[7:0], s_last, s_ready(out wire), m_valid(out reg), m_data(out reg [31:0]), m_keep(out reg [3:0]), m_last(out reg), m_ready.",
            "If s_keep[7:4]==0, skips second 32-bit beat and asserts m_last=s_last on the lower 32-bit beat.",
            "s_ready accepts new 64-bit word only when output buffer is draining final beat or empty.",
        ],
    ),
    base_synth.Blueprint(
        module_name="upsize_32to64_elastic_pack",
        family="elastic_reg_slice",
        title="32-to-64 Registered Upsizing Elastic Packer with Early tlast Flush",
        difficulty="hard",
        summary="Packs two consecutive 32-bit beats into one 64-bit output beat (lower word first); flushes immediately with upper zeros and m_keep[7:4]=0 if s_last arrives on the odd beat.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[31:0], s_keep[3:0], s_last, s_ready(out wire), m_valid(out reg), m_data(out reg [63:0]), m_keep(out reg [7:0]), m_last(out reg), m_ready.",
            "Supports continuous 1-beat/cycle input when m_ready=1 and clean backpressure when m_valid && !m_ready.",
            "Odd-length packets reset phase cleanly so the next packet starts in the lower 32 bits.",
        ],
    ),
    base_synth.Blueprint(
        module_name="credit_gated_elastic_slice",
        family="elastic_reg_slice",
        title="Credit-Flow-Controlled Registered Elastic Link Buffer",
        difficulty="hard",
        summary="Tracks downstream receiver credits initialized to init_credits; forwards beats from a 2-deep registered elastic buffer only while credit_cnt > 0 and increments credit_cnt on tx_cred_ret pulses.",
        requirements=[
            "Ports: clk, rst, init_credits[3:0], tx_cred_ret, s_valid, s_data[31:0], s_ready(out wire), m_valid(out reg), m_data(out reg [31:0]), credit_avail(out wire [4:0]).",
            "Handles simultaneous credit consumption (m_valid) and tx_cred_ret return on the same cycle without losing +1/-1 net change.",
            "Never sends m_valid=1 when credit_cnt==0 even if input buffer holds data.",
        ],
    ),
    base_synth.Blueprint(
        module_name="dual_vc_shared_skid_demux",
        family="elastic_reg_slice",
        title="2-VC Registered Demux Elastic Slice with Independent Skid Channels",
        difficulty="hard",
        summary="Routes incoming s_valid/s_data/s_vc[0] to output VC0 or VC1, each backed by its own independent registered valid/skid stage so head-of-line blocking on one VC stalls s_ready only for that VC or full slot.",
        requirements=[
            "Ports: clk, rst, s_valid, s_vc, s_data[31:0], s_ready(out wire), m0_valid(out reg), m0_data(out reg [31:0]), m0_ready, m1_valid(out reg), m1_data(out reg [31:0]), m1_ready.",
            "s_ready allows VC0 traffic even while VC1 is stalled (unless VC0's own 2-stage buffer is full).",
            "Both m0_valid and m1_valid update synchronously with zero combinational data feedthrough.",
        ],
    ),
    base_synth.Blueprint(
        module_name="speculative_rollback_slice",
        family="elastic_reg_slice",
        title="Speculative-Accept Commit/Abort Registered Elastic Stage",
        difficulty="hard",
        summary="Accepts speculative input beats into a holding flop while pending_tag tracks commit/abort resolution; promotes committed beat to m_valid or discards aborted beat cleanly without leaking to downstream.",
        requirements=[
            "Ports: clk, rst, s_valid, s_data[31:0], s_ready(out wire), resolve_valid, resolve_commit, m_valid(out reg), m_data(out reg [31:0]), m_ready, aborted_cnt(out reg [15:0]).",
            "At most one unresolved speculative beat is held; resolves in order even if commit/abort arrives on the same cycle as s_valid or m_ready.",
            "Aborted beats increment aborted_cnt and never assert m_valid.",
        ],
    ),
    base_synth.Blueprint(
        module_name="token_paced_elastic_slice",
        family="elastic_reg_slice",
        title="Leaky-Bucket Token-Gated Registered Elastic Shaper Slice",
        difficulty="hard",
        summary="Registered 2-entry elastic slice that emits downstream m_valid only when token_cnt >= 1; refills tokens by refill_amt every refill_period cycles capped at max_tokens.",
        requirements=[
            "Ports: clk, rst, refill_period[3:0], refill_amt[3:0], max_tokens[5:0], s_valid, s_data[31:0], s_ready(out wire), m_valid(out reg), m_data(out reg [31:0]), m_ready, tokens_out(out reg [5:0]).",
            "Simultaneous refill tick and token consume (m_valid && m_ready) computes next token_cnt atomically without underflow or overflow.",
            "Reset initializes token_cnt=max_tokens and clears output/skid valid.",
        ],
    ),
    # --- lock_credit_arb (9 blueprints) ---
    base_synth.Blueprint(
        module_name="arb_4w_burst_lock_quantum",
        family="lock_credit_arb",
        title="4-Way Registered Burst-Locked Round-Robin Arbiter with Quantum Cap",
        difficulty="hard",
        summary="Arbitrates 4 packet requesters using registered grant_oh[3:0], locking grant to the active winner until burst_last[i] OR max_burst beats expire, then rotating fairly on the next cycle.",
        requirements=[
            "Ports: clk, rst, req[3:0], burst_last[3:0], max_burst[3:0], ack_beat, grant_oh(out reg [3:0]), lock_active(out reg), quantum_hit(out reg).",
            "Strictly zero combinational feedback loops from grant_oh; registered lock state updates only when ack_beat=1 or winner drops req.",
            "quantum_hit pulses 1 cycle when a winner hits max_burst before asserting burst_last.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_strict_aging_fair",
        family="lock_credit_arb",
        title="4-Way Starvation-Bounded Aging + Round-Robin Registered Arbiter",
        difficulty="hard",
        summary="Maintains per-requester 5-bit wait-age counters incremented whenever req[i]=1 and !grant_oh[i]; any requester reaching age_limit triggers priority aging preemption over baseline round-robin.",
        requirements=[
            "Ports: clk, rst, req[3:0], age_limit[4:0], step_en, grant_oh(out reg [3:0]), aged_preempt(out reg), rr_ptr(out reg [1:0]).",
            "Among multiple simultaneously aged requesters, breaks ties deterministically by rotating from rr_ptr.",
            "Winning requester resets its age counter to 0 on the grant cycle.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_credit_nonworkconserving",
        family="lock_credit_arb",
        title="4-Port Credit-Aware Non-Work-Conserving Registered Arbiter",
        difficulty="hard",
        summary="Tracks 4 independent per-port 4-bit credit counters; only eligible requesters (req[i] && credit[i] > 0) compete in registered round-robin arbitration, consuming 1 credit per grant.",
        requirements=[
            "Ports: clk, rst, req[3:0], cred_ret[3:0], init_cred[3:0], step_en, grant_oh(out reg [3:0]), eligible_mask(out wire [3:0]).",
            "Simultaneous cred_ret[i] and grant_oh[i] on the same cycle leaves credit[i] unchanged.",
            "If all active requesters have credit==0, outputs grant_oh=4'b0000 without rotating rr_ptr.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_6w_2tier_prio_rr",
        family="lock_credit_arb",
        title="6-Way 2-Tier Strict Priority + Independent Per-Tier Round-Robin Arbiter",
        difficulty="hard",
        summary="Separates 6 requesters dynamically via high_prio[5:0]; any asserted high-priority request preempts low-priority traffic, with separate registered RR pointers ptr_hi[2:0] and ptr_lo[2:0].",
        requirements=[
            "Ports: clk, rst, req[5:0], high_prio[5:0], hold_en, grant_oh(out reg [5:0]), served_hi(out reg).",
            "hold_en=1 preserves current grant_oh if winner still asserts req; ptr_hi updates only on hi grants and ptr_lo only on lo grants.",
            "Zero latches and zero Verilator width warnings on 6-way modular rotation.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_lock_watchdog_timer",
        family="lock_credit_arb",
        title="4-Way Multi-Beat Lock-Mask Arbiter with Registered Timeout Watchdog",
        difficulty="hard",
        summary="Grants 4 requesters and honors lock_req[i] hold across multi-cycle transactions; if locked owner stalls beyond watchdog_max cycles without beat_done, forcibly releases lock and flags wdt_trip.",
        requirements=[
            "Ports: clk, rst, req[3:0], lock_req[3:0], beat_done, watchdog_max[4:0], grant_oh(out reg [3:0]), locked(out reg), wdt_trip(out reg [3:0]).",
            "wdt_trip[i] pulses 1 cycle for the offending master when forced unlock triggers, rotating priority past i.",
            "Registered grant_oh updates cleanly with zero combinational paths.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_cooldown_mask",
        family="lock_credit_arb",
        title="4-Way Per-Port Programmable Cooldown-Masked Registered Arbiter",
        difficulty="hard",
        summary="After requester i receives a grant, loads cooldown_cnt[i] = cooldown_cfg; masks requester i out of arbitration until its cooldown reaches 0, even if req[i] stays high.",
        requirements=[
            "Ports: clk, rst, req[3:0], cooldown_cfg[3:0], grant_oh(out reg [3:0]), cooldown_busy(out wire [3:0]).",
            "cooldown_cnt[i] decrements by 1 each cycle when non-zero; cooldown_cfg=0 allows consecutive back-to-back grants.",
            "Updates registered RR pointer past winning port only on non-zero grant_oh.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_dual_issue_bank_safe",
        family="lock_credit_arb",
        title="4-Way Dual-Issue Bank-Conflict-Aware Registered Pair Arbiter",
        difficulty="hard",
        summary="Grants up to 2 non-conflicting requesters per cycle from 4 requesters, where bank_id[i] (2 bits each) forbids issuing two requests targeting the same bank in the same cycle.",
        requirements=[
            "Ports: clk, rst, req[3:0], bank0[1:0], bank1[1:0], bank2[1:0], bank3[1:0], step_en, grant_mask(out reg [3:0]), rr_ptr(out reg [1:0]).",
            "Primary winner is chosen via rotating RR from rr_ptr; secondary winner is next rotating requester with distinct bank_id.",
            "If only one bank is requested across all active requesters, grants strictly 1 bit in grant_mask.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_tdm_skip_idle_slot",
        family="lock_credit_arb",
        title="4-Way Programmable 8-Slot TDM Calendar Arbiter with Skip-Idle",
        difficulty="hard",
        summary="Walks an 8-entry 2-bit slot calendar slot_owner[15:0]; when skip_idle=1, advances past idle slot owners in 1 registered lookup step to select the next active slot owner without wasting cycles.",
        requirements=[
            "Ports: clk, rst, req[3:0], slot_table[15:0], skip_idle, step_en, grant_oh(out reg [3:0]), slot_idx(out reg [2:0]).",
            "When req==0, grant_oh=0 and slot_idx holds.",
            "skip_idle=0 strictly grants slot_owner[slot_idx] only if active, else 0 and advances slot_idx by 1.",
        ],
    ),
    base_synth.Blueprint(
        module_name="arb_4w_deficit_wrr_packet",
        family="lock_credit_arb",
        title="4-Way Packet-Level Deficit Weighted Round-Robin Registered Arbiter",
        difficulty="hard",
        summary="Assigns programmable 4-bit weights w0..w3; on start of round loads deficit counters for active requesters and deducts pkt_len[2:0] upon packet completion, locking winner until pkt_last.",
        requirements=[
            "Ports: clk, rst, req[3:0], pkt_last[3:0], pkt_cost[2:0], w0[3:0], w1[3:0], w2[3:0], w3[3:0], beat_ack, grant_oh(out reg [3:0]), deficit0(out reg signed [5:0]).",
            "Idle requesters clear their deficit counter to 0 so unused credits never accumulate while idle.",
            "All counters and states are synchronous with zero combinational grant loops.",
        ],
    ),
    # --- proto_bridge_ctrl (9 blueprints) ---
    base_synth.Blueprint(
        module_name="ahb_split_retry_target_fsm",
        family="proto_bridge_ctrl",
        title="AHB-Lite Split/Wait-State Target Transaction Sequencer FSM",
        difficulty="hard",
        summary="Implements AHB target address/data pipeline phases supporting wait states (hreadyout=0), 2-cycle ERROR response (hreadyout=0 then hreadyout=1 with hresp=1), and backing register array of 8x32-bit words.",
        requirements=[
            "Ports: clk, rst, hsel, htrans[1:0], hwrite, haddr[4:0], hwdata[31:0], wait_cyc[2:0], err_on_odd_rd, hreadyout(out reg), hresp(out reg), hrdata(out reg [31:0]).",
            "Executes exact AMBA AHB 2-cycle error handshake whenever NONSEQ read hits odd word address with err_on_odd_rd=1.",
            "Captures address-phase control on hsel && hreadyout && htrans[1] and applies wait_cyc stall cycles in data phase.",
        ],
    ),
    base_synth.Blueprint(
        module_name="toggle_2phase_handshake_bridge",
        family="proto_bridge_ctrl",
        title="4-Phase Valid/Ready to 2-Phase Toggle Req/Ack Interlock Bridge",
        difficulty="hard",
        summary="Bridges a standard 4-phase (in_valid/in_ready/in_data) producer to a 2-phase NRZ toggle (tog_req/tog_ack) multi-cycle channel, supporting backpressure and round-trip completion counter.",
        requirements=[
            "Ports: clk, rst, in_valid, in_data[31:0], in_ready(out wire), tog_req(out reg), tog_ack, tog_data(out reg [31:0]), inflight(out wire), done_cnt(out reg [15:0]).",
            "Holds tog_data stable for the entire interval from tog_req toggle until tog_ack matches tog_req.",
            "in_ready=0 strictly whenever tog_req != tog_ack.",
        ],
    ),
    base_synth.Blueprint(
        module_name="apb_burst_unroller_wdt",
        family="proto_bridge_ctrl",
        title="Burst-to-APB3 Sequential Transaction Unroller with PREADY Timeout Watchdog",
        difficulty="hard",
        summary="Accepts multi-beat burst command (base_addr, len[3:0], wr, wdata) and unrolls sequential APB SETUP->ACCESS cycles across incrementing word addresses, aborting with wdt_err if pready stalls past timeout.",
        requirements=[
            "Ports: clk, rst, cmd_valid, cmd_wr, cmd_addr[11:0], cmd_len[3:0], cmd_wdata[31:0], cmd_ready(out wire), paddr(out reg [11:0]), psel(out reg), penable(out reg), pwrite(out reg), pwdata(out reg [31:0]), pready, prdata[31:0], pslverr, wdt_limit[4:0], rsp_valid(out reg), rsp_rdata(out reg [31:0]), rsp_err(out reg).",
            "Strictly follows APB protocol: psel=1, penable=0 in SETUP for 1 cycle, then penable=1 until pready=1 or timeout.",
            "On timeout or pslverr, pulses rsp_err=1 cleanly and stops remaining unrolled beats.",
        ],
    ),
    base_synth.Blueprint(
        module_name="wb_b4_pipelined_burst_master",
        family="proto_bridge_ctrl",
        title="Wishbone B4 Pipelined Burst Master Controller FSM",
        difficulty="hard",
        summary="Drives Wishbone B4 cyc_o/stb_o/we_o/adr_o/dat_o over N-beat pipelined transfers where cyc_o stays asserted until all outstanding stall_i-gated stb_o requests receive matching ack_i or err_i.",
        requirements=[
            "Ports: clk, rst, start, we, base_addr[15:0], beat_cnt[3:0], wdata_in[31:0], busy(out reg), cyc_o(out reg), stb_o(out reg), we_o(out reg), adr_o(out reg [15:0]), dat_o(out reg [31:0]), stall_i, ack_i, err_i, dat_i[31:0], ack_total(out reg [4:0]), err_seen(out reg).",
            "Advances adr_o only when stb_o && !stall_i; tracks outstanding_cnt = issued - acked accurately even on simultaneous issue and ack.",
            "Deasserts stb_o after beat_cnt requests accepted, holds cyc_o until outstanding_cnt==0 or err_i aborts.",
        ],
    ),
    base_synth.Blueprint(
        module_name="sdio_cmd48_crc7_seq",
        family="proto_bridge_ctrl",
        title="SDIO 48-Bit Command Serializer with Running CRC7 & Ncr Response Monitor",
        difficulty="hard",
        summary="Shifts 01 + cmd_idx[5:0] + cmd_arg[31:0] + live CRC7(x^7+x^3+1) + stop(1) onto cmd_out/cmd_oe, releases bus, then waits up to ncr_max cycles for start bit (0) on cmd_in before asserting resp_timeout.",
        requirements=[
            "Ports: clk, rst, cmd_start, cmd_idx[5:0], cmd_arg[31:0], ncr_max[5:0], cmd_in, cmd_oe(out reg), cmd_out(out reg), busy(out reg), resp_start_seen(out reg), resp_timeout(out reg), crc7_sent(out reg [6:0]).",
            "Computes CRC7 over all 40 header+arg bits on the fly during shifting and transmits MSB-first before final stop bit 1.",
            "Switches cmd_oe=0 immediately after stop bit and monitors cmd_in for low start bit within ncr_max cycles.",
        ],
    ),
    base_synth.Blueprint(
        module_name="axi4l_rw_scoreboard_ctrl",
        family="proto_bridge_ctrl",
        title="AXI4-Lite 5-Channel Register Bank with AW/W Decoupled Scoreboard",
        difficulty="hard",
        summary="Handles independent arrival order of AW and W channels (AW-first, W-first, or same-cycle) for 4x32-bit registers with byte strobes, returning BRESP and RDATA strictly per AXI4-Lite valid/ready rules.",
        requirements=[
            "Ports: clk, rst, awvalid, awaddr[3:0], awready(out reg), wvalid, wdata[31:0], wstrb[3:0], wready(out reg), bvalid(out reg), bresp(out reg [1:0]), bready, arvalid, araddr[3:0], arready(out reg), rvalid(out reg), rdata(out reg [31:0]), rresp(out reg [1:0]), rready.",
            "Accepts AW and W in ANY relative order without combinatorial coupling between awvalid/wready or wvalid/awready.",
            "Returns SLVERR (2'b10) if byte-address isn't 4-byte aligned, else OKAY (2'b00).",
        ],
    ),
    base_synth.Blueprint(
        module_name="hyperbus_ca_rwds_ctrl_fsm",
        family="proto_bridge_ctrl",
        title="HyperBus 6-Byte Command/Address & Variable-Latency RWDS Sequencer FSM",
        difficulty="hard",
        summary="Executes HyperBus transaction: shifts 48-bit CA header across 6 byte phases, samples rwds_in during initial latency (1x vs 2x latency doubling), waits remaining cycles, then enables data burst.",
        requirements=[
            "Ports: clk, rst, start, ca_header[47:0], base_lat[3:0], burst_bytes[4:0], rwds_in, cs_n(out reg), ca_out(out reg [7:0]), ca_valid(out reg), dq_oe(out reg), data_phase(out reg), done(out reg).",
            "If rwds_in==1 during CA phase, doubles base_lat delay before entering data_phase.",
            "All phase timers and outputs update synchronously with zero combinational latches.",
        ],
    ),
    base_synth.Blueprint(
        module_name="i3c_od_pp_hdr_arb_fsm",
        family="proto_bridge_ctrl",
        title="I3C Open-Drain Arbitration to Push-Pull High-Data-Rate Transition FSM",
        difficulty="hard",
        summary="Drives open-drain 7-bit address + RnW arbitration monitoring sda_in for arbitration loss, then switches to push-pull mode for payload bytes upon ACK before emitting STOP.",
        requirements=[
            "Ports: clk, rst, start, addr7[6:0], rnw, tx_byte[7:0], sda_in, scl_out(out reg), sda_out(out reg), sda_oe(out reg), push_pull_en(out reg), arb_lost(out reg), ack_ok(out reg), done(out reg).",
            "During open-drain phase, only pulls sda_oe=1 for 0 bits and checks sda_in==0 whenever releasing sda_oe=0 (detecting arb_lost).",
            "Switches push_pull_en=1 strictly after address ACK=0 before driving payload bits.",
        ],
    ),
    base_synth.Blueprint(
        module_name="qspi_xip_mode_cont_fsm",
        family="proto_bridge_ctrl",
        title="QSPI XIP Continuous-Read Mode-Bit Manager FSM",
        difficulty="hard",
        summary="Tracks whether QSPI flash is in continuous XIP mode (M5:4 == 2'b10): first read sends full opcode+addr+mode+dummy, subsequent hits skip opcode and jump straight to addr+mode+dummy unless force_exit=1.",
        requirements=[
            "Ports: clk, rst, force_exit, req_valid, req_addr[23:0], req_ready(out wire), xip_active(out reg), cs_n(out reg), phase_code(out reg [2:0]), op_skipped(out reg), done_pulse(out reg).",
            "force_exit=1 triggers a 2-nibble mode-exit sequence (0xFF) clearing xip_active=0 cleanly before accepting new reads.",
            "Reports exact phase_code transitions (IDLE/CMD/ADDR/MODE/DUMMY/DATA/EXIT) with single-cycle done_pulse.",
        ],
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize & EDA-verify Wave-3 Frontier-Hard RTL curriculum")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[3] / ".env")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "synth_curriculum_v3_frontier.jsonl"
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path(__file__).resolve().parent / "curriculum_v3_usage_ledger.json"
    )
    parser.add_argument(
        "--heldout",
        type=Path,
        nargs="+",
        default=[
            Path(__file__).resolve().parents[1] / "datasets" / "eval.jsonl",
            Path(__file__).resolve().parents[1] / "datasets" / "ood_family.jsonl",
            Path(__file__).resolve().parent / "synth_train_hard.jsonl",
            Path(__file__).resolve().parent / "synth_curriculum_v2_hard.jsonl",
        ],
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extra-bugs-per-design", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--swap-providers", action="store_true")
    parser.add_argument("--force-provider", choices=["baseten", "nebius"], default=None)
    parser.add_argument("--force-model", default=None)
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

    selected = FRONTIER_V3_BLUEPRINTS[: args.limit] if args.limit is not None else FRONTIER_V3_BLUEPRINTS

    def _run_bp(item: tuple[int, base_synth.Blueprint]) -> None:
        idx, bp = item
        if bp.module_name.lower() in seen_modules:
            return
        provider = args.force_provider or providers[idx % 2]
        model = (
            args.force_model
            or base_synth.DEFAULT_ENDPOINTS[provider][(idx // 2) % len(base_synth.DEFAULT_ENDPOINTS[provider])]
        )
        api_key = env["NEBIUS_API_KEY"] if provider == "nebius" else env["BASETEN_API_KEY"]
        base_synth._log(f"[v3 {idx + 1}/{len(selected)}] {bp.module_name} ({bp.family}) via {provider}:{model}")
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

    base_synth._log(f"Frontier v3 synthesis done: total={len(accepted)} rows in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
