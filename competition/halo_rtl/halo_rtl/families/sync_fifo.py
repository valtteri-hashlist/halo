"""Family 1: Parameterized Synchronous FIFO generator (clean-room Verilog-2001)."""

from __future__ import annotations

import math
import random
from typing import Any

from .common import (
    Port,
    RTLTask,
    build_prompt,
    build_stub_rtl,
    compute_spec_hash,
)

FAMILY_NAME = "sync_fifo"

BUG_TYPES = (
    "off_by_one_full",
    "missing_overflow_guard",
    "wrong_af_cmp",
    "missing_rst_rd_ptr",
    "wrong_read_mode",
    "inferred_latch_flag",
)


def _ports(data_w: int, cnt_w: int, fwft: bool) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("wr_en", "input", 1),
        Port("wr_data", "input", data_w),
        Port("rd_en", "input", 1),
        Port("rd_data", "output", data_w, is_reg=not fwft),
        Port("full", "output", 1, is_reg=False),
        Port("empty", "output", 1, is_reg=False),
        Port("almost_full", "output", 1, is_reg=False),
        Port("almost_empty", "output", 1, is_reg=False),
        Port("count", "output", cnt_w, is_reg=True),
        Port("overflow", "output", 1, is_reg=True),
        Port("underflow", "output", 1, is_reg=True),
    ]


def _render_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    data_w: int = params["data_w"]
    depth: int = params["depth"]
    fwft: bool = params["fwft"]
    af_thresh: int = params["af_thresh"]
    ae_thresh: int = params["ae_thresh"]
    addr_w = int(math.log2(depth))
    cnt_w = addr_w + 1

    eff_fwft = (not fwft) if ("wrong_read_mode" in bug_tags) else fwft
    latch_bug = "inferred_latch_flag" in bug_tags
    ports = _ports(data_w, cnt_w, eff_fwft)

    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        if latch_bug and p.name == "almost_full":
            p = Port("almost_full", "output", 1, is_reg=True)
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    full_val = depth - 1 if "off_by_one_full" in bug_tags else depth
    do_wr_expr = "wr_en" if "missing_overflow_guard" in bug_tags else "wr_en && !full"
    af_op = ">" if "wrong_af_cmp" in bug_tags else ">="

    lines = header + [
        f"    reg [{data_w - 1}:0] mem [0:{depth - 1}];",
        f"    reg [{addr_w - 1}:0] wr_ptr;",
        f"    reg [{addr_w - 1}:0] rd_ptr;",
        "",
        f"    assign full         = (count == {cnt_w}'d{full_val});",
        f"    assign empty        = (count == {cnt_w}'d0);",
        f"    assign almost_empty = (count <= {cnt_w}'d{ae_thresh});",
    ]
    if latch_bug:
        lines += [
            "    always @(*) begin",
            f"        if (count >= {cnt_w}'d{af_thresh}) begin",
            "            almost_full = 1'b1;",
            "        end",
            "    end",
        ]
    else:
        lines.append(f"    assign almost_full  = (count {af_op} {cnt_w}'d{af_thresh});")

    lines += [
        "",
        f"    wire do_write = {do_wr_expr};",
        "    wire do_read  = rd_en && !empty;",
    ]
    if eff_fwft:
        lines.append(f"    assign rd_data = empty ? {data_w}'d0 : mem[rd_ptr];")

    lines += [
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        f"            wr_ptr    <= {addr_w}'d0;",
    ]
    if "missing_rst_rd_ptr" not in bug_tags:
        lines.append(f"            rd_ptr    <= {addr_w}'d0;")
    lines += [
        f"            count     <= {cnt_w}'d0;",
        "            overflow  <= 1'b0;",
        "            underflow <= 1'b0;",
    ]
    if not eff_fwft:
        lines.append(f"            rd_data   <= {data_w}'d0;")
    lines += [
        "        end else begin",
        "            overflow  <= wr_en && full;",
        "            underflow <= rd_en && empty;",
        "            if (do_write) begin",
        "                mem[wr_ptr] <= wr_data;",
        f"                wr_ptr      <= wr_ptr + {addr_w}'d1;",
        "            end",
        "            if (do_read) begin",
    ]
    if not eff_fwft:
        lines.append("                rd_data <= mem[rd_ptr];")
    lines += [
        f"                rd_ptr  <= rd_ptr + {addr_w}'d1;",
        "            end",
        "            case ({do_write, do_read})",
        f"                2'b10:   count <= count + {cnt_w}'d1;",
        f"                2'b01:   count <= count - {cnt_w}'d1;",
        "                default: count <= count;",
        "            endcase",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    data_w: int = params["data_w"]
    depth: int = params["depth"]
    fwft: bool = params["fwft"]
    af_thresh: int = params["af_thresh"]
    ae_thresh: int = params["ae_thresh"]
    addr_w = int(math.log2(depth))
    cnt_w = addr_w + 1
    data_mask = (1 << data_w) - 1

    fwft_int = 1 if fwft else 0
    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                  clk = 1'b0;
    reg                  rst = 1'b1;
    reg                  wr_en = 1'b0;
    reg  [{data_w - 1}:0] wr_data = {data_w}'d0;
    reg                  rd_en = 1'b0;
    wire [{data_w - 1}:0] rd_data;
    wire                 full;
    wire                 empty;
    wire                 almost_full;
    wire                 almost_empty;
    wire [{cnt_w - 1}:0] count;
    wire                 overflow;
    wire                 underflow;

    {module_name} dut (
        .clk(clk),
        .rst(rst),
        .wr_en(wr_en),
        .wr_data(wr_data),
        .rd_en(rd_en),
        .rd_data(rd_data),
        .full(full),
        .empty(empty),
        .almost_full(almost_full),
        .almost_empty(almost_empty),
        .count(count),
        .overflow(overflow),
        .underflow(underflow)
    );

    always #5 clk = ~clk;

    reg [{data_w - 1}:0] ref_mem [0:{depth - 1}];
    integer ref_wr, ref_rd, ref_cnt;
    reg [{data_w - 1}:0] ref_rd_reg;
    reg ref_ovf, ref_udf;

    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task check_state(input integer cyc, input wr_i, input rd_i, input [{data_w - 1}:0] wd_i);
        reg [{data_w - 1}:0] exp_rd;
        reg exp_full, exp_empty, exp_af, exp_ae;
        begin
            exp_full  = (ref_cnt == {depth});
            exp_empty = (ref_cnt == 0);
            exp_af    = (ref_cnt >= {af_thresh});
            exp_ae    = (ref_cnt <= {ae_thresh});
            exp_rd    = ({fwft_int} != 0) ? (exp_empty ? {data_w}'d0 : ref_mem[ref_rd]) : ref_rd_reg;
            checks = checks + 1;
            if (rd_data !== exp_rd || full !== exp_full || empty !== exp_empty ||
                almost_full !== exp_af || almost_empty !== exp_ae ||
                count !== ref_cnt[{cnt_w - 1}:0] || overflow !== ref_ovf || underflow !== ref_udf) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,wr=%0b,rd=%0b,wd=0x%0h expected=rd=0x%0h,cnt=%0d,f=%0b,e=%0b,af=%0b,ae=%0b,ovf=%0b,udf=%0b got=rd=0x%0h,cnt=%0d,f=%0b,e=%0b,af=%0b,ae=%0b,ovf=%0b,udf=%0b",
                        cyc, rst, wr_i, rd_i, wd_i,
                        exp_rd, ref_cnt, exp_full, exp_empty, exp_af, exp_ae, ref_ovf, ref_udf,
                        rd_data, count, full, empty, almost_full, almost_empty, overflow, underflow);
                end
            end
        end
    endtask

    task step_cycle(input r_i, input wr_i, input rd_i, input [{data_w - 1}:0] wd_i);
        reg do_w, do_r;
        begin
            rst     = r_i;
            wr_en   = wr_i;
            rd_en   = rd_i;
            wr_data = wd_i;
            @(posedge clk);
            #1;
            if (r_i) begin
                ref_wr     = 0;
                ref_rd     = 0;
                ref_cnt    = 0;
                ref_rd_reg = {data_w}'d0;
                ref_ovf    = 1'b0;
                ref_udf    = 1'b0;
            end else begin
                do_w    = wr_i && (ref_cnt < {depth});
                do_r    = rd_i && (ref_cnt > 0);
                ref_ovf = wr_i && (ref_cnt == {depth});
                ref_udf = rd_i && (ref_cnt == 0);
                if (do_w) begin
                    ref_mem[ref_wr] = wd_i;
                    ref_wr = (ref_wr + 1) % {depth};
                end
                if (do_r) begin
                    if ({fwft_int} == 0) ref_rd_reg = ref_mem[ref_rd];
                    ref_rd = (ref_rd + 1) % {depth};
                end
                if (do_w && !do_r) ref_cnt = ref_cnt + 1;
                else if (!do_w && do_r) ref_cnt = ref_cnt - 1;
            end
            cycle_idx = cycle_idx + 1;
            check_state(cycle_idx, wr_i, rd_i, wd_i);
        end
    endtask

    integer i;
    reg w_bit, r_bit;
    reg [{data_w - 1}:0] rand_d;
    initial begin
        ref_wr = 0; ref_rd = 0; ref_cnt = 0; ref_rd_reg = {data_w}'d0; ref_ovf = 0; ref_udf = 0;
        // Phase 1: reset + underflow on empty
        step_cycle(1'b1, 1'b0, 1'b0, {data_w}'d0);
        step_cycle(1'b1, 1'b1, 1'b1, {data_w}'d1);
        step_cycle(1'b0, 1'b0, 1'b1, {data_w}'d0);
        // Phase 2: fill to full + 2 overflow attempts
        for (i = 0; i < {depth + 2}; i = i + 1) begin
            lfsr = next_rng(lfsr);
            rand_d = lfsr[{data_w - 1}:0] & {data_w}'h{data_mask:x};
            step_cycle(1'b0, 1'b1, 1'b0, rand_d);
        end
        // Phase 3: simultaneous read+write at full
        lfsr = next_rng(lfsr);
        step_cycle(1'b0, 1'b1, 1'b1, lfsr[{data_w - 1}:0]);
        // Phase 4: drain completely + underflow
        for (i = 0; i < {depth + 2}; i = i + 1) begin
            step_cycle(1'b0, 1'b0, 1'b1, {data_w}'d0);
        end
        // Phase 5: mid-run reset check (catches missing rd_ptr reset)
        for (i = 0; i < {max(2, depth // 2)}; i = i + 1) begin
            lfsr = next_rng(lfsr);
            step_cycle(1'b0, 1'b1, 1'b0, lfsr[{data_w - 1}:0]);
        end
        step_cycle(1'b0, 1'b0, 1'b1, {data_w}'d0);
        step_cycle(1'b1, 1'b0, 1'b0, {data_w}'d0);
        // Phase 6: randomized stress
        for (i = 0; i < 160; i = i + 1) begin
            lfsr = next_rng(lfsr);
            w_bit = lfsr[0];
            r_bit = lfsr[1];
            rand_d = lfsr[31:{32 - data_w}];
            step_cycle(1'b0, w_bit, r_bit, rand_d);
        end
        if (mismatches == 0) begin
            $display("PASS total_cycles=%0d checks=%0d", cycle_idx, checks);
        end else begin
            $display("FAIL mismatches=%0d total_cycles=%0d checks=%0d", mismatches, cycle_idx, checks);
        end
        $finish;
    end
endmodule
"""


def enumerate_param_space() -> list[dict[str, Any]]:
    """Deterministic grid of valid sync_fifo parameterizations."""
    grid: list[dict[str, Any]] = []
    for data_w in (8, 12, 16, 24, 32):
        for depth in (4, 8, 16, 32):
            for fwft in (False, True):
                af_options = sorted({max(1, depth - 1), max(1, depth - depth // 4)})
                ae_options = sorted({1, max(1, depth // 4)})
                for af in af_options:
                    for ae in ae_options:
                        if ae <= af and af < depth:
                            grid.append(
                                {
                                    "data_w": data_w,
                                    "depth": depth,
                                    "fwft": fwft,
                                    "af_thresh": af,
                                    "ae_thresh": ae,
                                }
                            )
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    """Generate fresh unseen parameterizations (including depths/widths outside default grid)."""
    data_w = rng.choice([8, 10, 12, 14, 16, 20, 24, 28, 32])
    depth = rng.choice([4, 8, 16, 32, 64])
    fwft = rng.choice([False, True])
    ae = rng.randint(1, max(1, depth // 2))
    af = rng.randint(ae, depth - 1)
    return {
        "data_w": data_w,
        "depth": depth,
        "fwft": fwft,
        "af_thresh": af,
        "ae_thresh": ae,
    }


def build_task(
    *,
    task_id: str,
    split: str,
    params: dict[str, Any],
    mode: str,
    difficulty: str,
    rng: random.Random,
) -> RTLTask:
    data_w: int = params["data_w"]
    depth: int = params["depth"]
    fwft: bool = params["fwft"]
    af_thresh: int = params["af_thresh"]
    ae_thresh: int = params["ae_thresh"]
    cnt_w = int(math.log2(depth)) + 1

    module_name = f"sync_fifo_{data_w}x{depth}_{'fwft' if fwft else 'reg'}"
    ports = _ports(data_w, cnt_w, fwft)
    gold_rtl = _render_rtl(module_name, params)

    bug_tags: tuple[str, ...] = ()
    if mode == "design_from_spec":
        starter_code = build_stub_rtl(module_name, ports)
    else:
        n_bugs = 2 if difficulty == "hard" else 1
        # Avoid incompatible pair (wrong_af_cmp + inferred_latch_flag both modify almost_full).
        pool = list(BUG_TYPES)
        first = rng.choice(pool)
        chosen = [first]
        if n_bugs == 2:
            pool2 = [
                b
                for b in pool
                if b != first and not ({first, b} == {"wrong_af_cmp", "inferred_latch_flag"})
            ]
            chosen.append(rng.choice(pool2))
        bug_tags = tuple(sorted(chosen))
        starter_code = _render_rtl(module_name, params, bug_tags=bug_tags)

    tb_seed = rng.randint(1, 0x7FFFFFFE)
    testbench_sv = _render_tb(module_name, params, tb_seed)
    read_desc = (
        f"First-Word Fall-Through (FWFT): `rd_data` combinationally presents the head entry whenever `!empty`, "
        f"and drives `{data_w}'d0` when `empty`. Asserting `rd_en && !empty` pops the head on `posedge clk`."
        if fwft
        else f"Registered read: on `posedge clk` when `rd_en && !empty`, `rd_data` captures the head entry and advances the read pointer. On reset `rd_data` clears to `{data_w}'d0`."
    )
    spec_bullets = [
        f"Synchronous active-high reset `rst` on `posedge clk` clears pointers, `count`, `overflow`, `underflow`"
        + ("." if fwft else ", and `rd_data`."),
        f"FIFO capacity is `DEPTH = {depth}` entries of `DATA_W = {data_w}` bits (`count` is {cnt_w}-bit unsigned, range `0..{depth}`).",
        "`full = (count == DEPTH)`, `empty = (count == 0)`.",
        f"`almost_full = (count >= {af_thresh})`, `almost_empty = (count <= {ae_thresh})`.",
        "Writes are accepted only when `wr_en && !full`; reads only when `rd_en && !empty`. Simultaneous accepted write and read keeps `count` unchanged.",
        read_desc,
        "1-cycle registered guard pulses on `posedge clk`: `overflow <= wr_en && full`, `underflow <= rd_en && empty`. Rejected writes/reads must never corrupt pointers, memory, or `count`.",
    ]
    prompt = build_prompt(
        title=f"Synchronous FIFO ({data_w}-bit x {depth}, {'FWFT' if fwft else 'Registered Read'})",
        module_name=module_name,
        mode=mode,
        ports=ports,
        spec_bullets=spec_bullets,
        starter_code=starter_code,
    )
    spec_hash = compute_spec_hash(FAMILY_NAME, mode, params, bug_tags)
    return RTLTask(
        task_id=task_id,
        family=FAMILY_NAME,
        mode=mode,
        difficulty=difficulty,
        split=split,
        module_name=module_name,
        params=params,
        prompt=prompt,
        starter_code=starter_code,
        testbench_sv=testbench_sv,
        gold_rtl=gold_rtl,
        spec_hash=spec_hash,
        bug_tags=bug_tags,
    )
