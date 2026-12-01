"""Family 6 (OOD Held-Out Family): Parameterized DSP Pipelines (Sat-MAC, Sym-FIR, Barrel-ALU)."""

from __future__ import annotations

import random
from typing import Any

from .common import (
    Port,
    RTLTask,
    build_prompt,
    build_stub_rtl,
    compute_spec_hash,
)

FAMILY_NAME = "dsp_pipe"

MAC_BUGS = ("mac_no_saturation", "mac_wrong_clear_stage", "mac_valid_skew")
FIR_BUGS = ("fir_missing_round", "fir_no_saturation", "fir_asymmetric_bug")
ALU_BUGS = ("alu_logical_not_arith_shr", "alu_wrap_instead_of_sat", "alu_wrong_rotate")


def _mac_ports(in_w: int, acc_w: int) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("valid_in", "input", 1),
        Port("clear_acc", "input", 1),
        Port("a", "input", in_w),
        Port("b", "input", in_w),
        Port("valid_out", "output", 1, is_reg=True),
        Port("acc_out", "output", acc_w, is_reg=True),
        Port("sat_flag", "output", 1, is_reg=True),
    ]


def _fir_ports(in_w: int, out_w: int) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("valid_in", "input", 1),
        Port("x_in", "input", in_w),
        Port("valid_out", "output", 1, is_reg=True),
        Port("y_out", "output", out_w, is_reg=True),
    ]


def _alu_ports(data_w: int) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("valid_in", "input", 1),
        Port("op", "input", 3),
        Port("a", "input", data_w),
        Port("b", "input", data_w),
        Port("valid_out", "output", 1, is_reg=True),
        Port("result", "output", data_w, is_reg=True),
        Port("overflow", "output", 1, is_reg=True),
    ]


def _render_mac_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    in_w: int = params["in_w"]
    acc_w: int = params["acc_w"]
    signed_mode: bool = params["signed_mode"]
    pipe_stages: int = params["pipe_stages"]

    prod_w = 2 * in_w
    sum_w = max(acc_w, prod_w) + 2
    no_sat = "mac_no_saturation" in bug_tags
    wrong_clr = "mac_wrong_clear_stage" in bug_tags
    valid_skew = "mac_valid_skew" in bug_tags

    ports = _mac_ports(in_w, acc_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    if signed_mode:
        max_pos = (1 << (acc_w - 1)) - 1
        min_neg = 1 << (acc_w - 1)
        ext_a = f"{{{{{in_w}{{a[{in_w - 1}]}}}}, a}}"
        ext_b = f"{{{{{in_w}{{b[{in_w - 1}]}}}}, b}}"
        prod_expr = f"$signed({ext_a}) * $signed({ext_b})"
        prod_ext = f"{{{{{sum_w - prod_w}{{prod_r[{prod_w - 1}]}}}}, prod_r}}"
        acc_ext = f"{{{{{sum_w - acc_w}{{acc_r[{acc_w - 1}]}}}}, acc_r}}"
        max_wide = f"{{{{{sum_w - acc_w}{{1'b0}}}}, {acc_w}'h{max_pos:x}}}"
        min_wide = f"{{{{{sum_w - acc_w}{{1'b1}}}}, {acc_w}'h{min_neg:x}}}"
        sat_logic = [
            f"    wire signed [{sum_w - 1}:0] sum_wide = $signed(base_wide) + $signed({prod_ext});",
            f"    wire signed [{sum_w - 1}:0] max_val  = $signed({max_wide});",
            f"    wire signed [{sum_w - 1}:0] min_val  = $signed({min_wide});",
            "    wire ovf_hi = (sum_wide > max_val);",
            "    wire ovf_lo = (sum_wide < min_val);",
            f"    wire [{acc_w - 1}:0] next_acc = {'sum_wide[' + str(acc_w - 1) + ':0]' if no_sat else f"(ovf_hi ? {acc_w}'h{max_pos:x} : (ovf_lo ? {acc_w}'h{min_neg:x} : sum_wide[{acc_w - 1}:0]))"};",
            f"    wire next_sat = {"1'b0" if no_sat else '(ovf_hi || ovf_lo)'};",
        ]
    else:
        max_u = (1 << acc_w) - 1
        ext_a = f"{{{{{in_w}{{1'b0}}}}, a}}"
        ext_b = f"{{{{{in_w}{{1'b0}}}}, b}}"
        prod_expr = f"{ext_a} * {ext_b}"
        prod_ext = f"{{{{{sum_w - prod_w}{{1'b0}}}}, prod_r}}"
        acc_ext = f"{{{{{sum_w - acc_w}{{1'b0}}}}, acc_r}}"
        max_wide = f"{{{{{sum_w - acc_w}{{1'b0}}}}, {acc_w}'h{max_u:x}}}"
        sat_logic = [
            f"    wire [{sum_w - 1}:0] sum_wide = base_wide + {prod_ext};",
            f"    wire ovf_hi = (sum_wide > {max_wide});",
            f"    wire [{acc_w - 1}:0] next_acc = {'sum_wide[' + str(acc_w - 1) + ':0]' if no_sat else f"(ovf_hi ? {acc_w}'h{max_u:x} : sum_wide[{acc_w - 1}:0])"};",
            f"    wire next_sat = {"1'b0" if no_sat else 'ovf_hi'};",
        ]

    clr_sel = "clear_acc" if wrong_clr else "clr1_r"
    lines = (
        header
        + [
            f"    reg [{prod_w - 1}:0] prod_r;",
            "    reg                  v1_r;",
            "    reg                  clr1_r;",
            f"    reg [{acc_w - 1}:0] acc_r;",
            "    reg                  sat_r;",
            "    reg                  v2_r;",
            "",
            f"    wire [{sum_w - 1}:0] base_wide = {clr_sel} ? {sum_w}'d0 : {acc_ext};",
        ]
        + sat_logic
        + [
            "",
            "    always @(posedge clk) begin",
            "        if (rst) begin",
            f"            prod_r    <= {prod_w}'d0;",
            "            v1_r      <= 1'b0;",
            "            clr1_r    <= 1'b0;",
            f"            acc_r     <= {acc_w}'d0;",
            "            sat_r     <= 1'b0;",
            "            v2_r      <= 1'b0;",
            "            valid_out <= 1'b0;",
            f"            acc_out   <= {acc_w}'d0;",
            "            sat_flag  <= 1'b0;",
            "        end else begin",
            "            // Stage 1: multiply",
            "            v1_r   <= valid_in;",
            "            clr1_r <= clear_acc;",
            "            if (valid_in) begin",
            f"                prod_r <= {prod_expr};",
            "            end",
            "            // Stage 2: saturating accumulate",
            "            v2_r <= v1_r;",
            "            if (v1_r) begin",
            "                acc_r <= next_acc;",
            "                sat_r <= next_sat;",
            "            end",
        ]
    )
    if pipe_stages == 2:
        lines += [
            f"            valid_out <= {'v2_r' if valid_skew else 'v1_r'};",
            "            if (v1_r) begin",
            "                acc_out  <= next_acc;",
            "                sat_flag <= next_sat;",
            "            end",
        ]
    else:
        lines += [
            "            // Stage 3: output register",
            f"            valid_out <= {'v1_r' if valid_skew else 'v2_r'};",
            "            acc_out   <= acc_r;",
            "            sat_flag  <= sat_r;",
        ]
    lines += [
        "        end",
        "    end",
    ]
    if pipe_stages == 2:
        # Touch v2_r/sat_r only if used to prevent UNUSEDSIGNAL in 2-stage mode; remove unused stage2 regs cleanly!
        pass
    lines += ["endmodule", ""]

    if pipe_stages == 2:
        # Re-render cleanly without unused v2_r/sat_r registers so Verilator -Wall has zero UNUSEDSIGNAL warnings.
        clean_lines = header + [
            f"    reg [{prod_w - 1}:0] prod_r;",
            "    reg                  v1_r;",
            "    reg                  clr1_r;",
            f"    reg [{acc_w - 1}:0] acc_r;",
        ]
        if valid_skew:
            clean_lines.append("    reg                  v2_r;")
        clean_lines += (
            [
                "",
                f"    wire [{sum_w - 1}:0] base_wide = {clr_sel} ? {sum_w}'d0 : {acc_ext};",
            ]
            + sat_logic
            + [
                "",
                "    always @(posedge clk) begin",
                "        if (rst) begin",
                f"            prod_r    <= {prod_w}'d0;",
                "            v1_r      <= 1'b0;",
                "            clr1_r    <= 1'b0;",
                f"            acc_r     <= {acc_w}'d0;",
            ]
        )
        if valid_skew:
            clean_lines.append("            v2_r      <= 1'b0;")
        clean_lines += [
            "            valid_out <= 1'b0;",
            f"            acc_out   <= {acc_w}'d0;",
            "            sat_flag  <= 1'b0;",
            "        end else begin",
            "            v1_r   <= valid_in;",
            "            clr1_r <= clear_acc;",
            "            if (valid_in) begin",
            f"                prod_r <= {prod_expr};",
            "            end",
        ]
        if valid_skew:
            clean_lines += [
                "            v2_r      <= v1_r;",
                "            valid_out <= v2_r;",
            ]
        else:
            clean_lines.append("            valid_out <= v1_r;")
        clean_lines += [
            "            if (v1_r) begin",
            "                acc_r    <= next_acc;",
            "                acc_out  <= next_acc;",
            "                sat_flag <= next_sat;",
            "            end",
            "        end",
            "    end",
            "endmodule",
            "",
        ]
        return "\n".join(clean_lines)
    return "\n".join(lines)


def _render_mac_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    in_w: int = params["in_w"]
    acc_w: int = params["acc_w"]
    signed_mode: bool = params["signed_mode"]
    pipe_stages: int = params["pipe_stages"]
    signed_int = 1 if signed_mode else 0
    max_s = (1 << (acc_w - 1)) - 1
    min_s = -(1 << (acc_w - 1))
    max_u = (1 << acc_w) - 1

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                  clk = 1'b0;
    reg                  rst = 1'b1;
    reg                  valid_in = 1'b0;
    reg                  clear_acc = 1'b0;
    reg  [{in_w - 1}:0]  a = {in_w}'d0;
    reg  [{in_w - 1}:0]  b = {in_w}'d0;
    wire                 valid_out;
    wire [{acc_w - 1}:0] acc_out;
    wire                 sat_flag;

    {module_name} dut (
        .clk(clk), .rst(rst), .valid_in(valid_in), .clear_acc(clear_acc),
        .a(a), .b(b), .valid_out(valid_out), .acc_out(acc_out), .sat_flag(sat_flag)
    );

    always #5 clk = ~clk;

    reg signed [63:0] p1 = 0, ref_acc = 0, s2_acc = 0, s3_acc = 0;
    reg v1 = 0, c1 = 0, v2 = 0, s2_sat = 0, v3 = 0, s3_sat = 0;

    integer cycle_idx = 0, checks = 0, mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task step_cycle(input r_i, input vi_i, input cl_i, input [{in_w - 1}:0] a_i, input [{in_w - 1}:0] b_i);
        reg signed [63:0] ai_s, bi_s, sum_s, clamped;
        reg sat_now;
        reg exp_v, exp_sat;
        reg [{acc_w - 1}:0] exp_acc;
        begin
            rst = r_i; valid_in = vi_i; clear_acc = cl_i; a = a_i; b = b_i;
            @(posedge clk);
            #1;
            if (r_i) begin
                p1 = 0; v1 = 0; c1 = 0; ref_acc = 0;
                v2 = 0; s2_acc = 0; s2_sat = 0;
                v3 = 0; s3_acc = 0; s3_sat = 0;
            end else begin
                // Stage 3 captures stage 2
                v3 = v2; s3_acc = s2_acc; s3_sat = s2_sat;
                // Stage 2 consumes stage 1
                v2 = v1;
                if (v1) begin
                    sum_s = (c1 ? 64'sd0 : ref_acc) + p1;
                    if ({signed_int} != 0) begin
                        if (sum_s > 64'sd{max_s}) begin clamped = 64'sd{max_s}; sat_now = 1'b1; end
                        else if (sum_s < -64'sd{abs(min_s)}) begin clamped = -64'sd{abs(min_s)}; sat_now = 1'b1; end
                        else begin clamped = sum_s; sat_now = 1'b0; end
                    end else begin
                        if (sum_s > 64'sd{max_u}) begin clamped = 64'sd{max_u}; sat_now = 1'b1; end
                        else begin clamped = sum_s; sat_now = 1'b0; end
                    end
                    ref_acc = clamped; s2_acc = clamped; s2_sat = sat_now;
                end
                // Stage 1 captures inputs
                v1 = vi_i; c1 = cl_i;
                if (vi_i) begin
                    if ({signed_int} != 0) begin
                        ai_s = {{{{{64 - in_w}{{a_i[{in_w - 1}]}}}}, a_i}};
                        bi_s = {{{{{64 - in_w}{{b_i[{in_w - 1}]}}}}, b_i}};
                    end else begin
                        ai_s = {{{{{64 - in_w}{{1'b0}}}}, a_i}};
                        bi_s = {{{{{64 - in_w}{{1'b0}}}}, b_i}};
                    end
                    p1 = ai_s * bi_s;
                end
            end
            exp_v   = ({pipe_stages} == 2) ? v2 : v3;
            exp_acc = ({pipe_stages} == 2) ? s2_acc[{acc_w - 1}:0] : s3_acc[{acc_w - 1}:0];
            exp_sat = ({pipe_stages} == 2) ? s2_sat : s3_sat;
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (valid_out !== exp_v || (exp_v && (acc_out !== exp_acc || sat_flag !== exp_sat))) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,vi=%0b,clr=%0b,a=0x%0h,b=0x%0h expected=vo=%0b,acc=0x%0h,sat=%0b got=vo=%0b,acc=0x%0h,sat=%0b",
                        cycle_idx, r_i, vi_i, cl_i, a_i, b_i, exp_v, exp_acc, exp_sat, valid_out, acc_out, sat_flag);
                end
            end
        end
    endtask

    integer i;
    reg [{in_w - 1}:0] av, bv;
    initial begin
        step_cycle(1'b1, 1'b0, 1'b0, {in_w}'d0, {in_w}'d0);
        step_cycle(1'b1, 1'b1, 1'b1, {in_w}'d1, {in_w}'d1);
        // Directed saturation push (positive and negative/max)
        for (i = 0; i < 40; i = i + 1) begin
            av = ({signed_int} != 0) ? {in_w}'h{(1 << (in_w - 1)) - 1:x} : {in_w}'h{(1 << in_w) - 1:x};
            bv = av;
            step_cycle(1'b0, 1'b1, (i == 0), av, bv);
        end
        // Negative saturation push for signed
        if ({signed_int} != 0) begin
            for (i = 0; i < 40; i = i + 1) begin
                av = {in_w}'h{1 << (in_w - 1):x};
                bv = {in_w}'h{(1 << (in_w - 1)) - 1:x};
                step_cycle(1'b0, 1'b1, (i == 0), av, bv);
            end
        end
        // Randomized stress
        for (i = 0; i < 140; i = i + 1) begin
            lfsr = next_rng(lfsr);
            av = lfsr[{in_w - 1}:0];
            bv = lfsr[31:{32 - in_w}];
            step_cycle(1'b0, (lfsr[1:0] != 2'b00), (lfsr[5:2] == 4'hF), av, bv);
        end
        step_cycle(1'b0, 1'b0, 1'b0, {in_w}'d0, {in_w}'d0);
        step_cycle(1'b0, 1'b0, 1'b0, {in_w}'d0, {in_w}'d0);
        if (mismatches == 0) $display("PASS total_cycles=%0d checks=%0d", cycle_idx, checks);
        else $display("FAIL mismatches=%0d total_cycles=%0d checks=%0d", mismatches, cycle_idx, checks);
        $finish;
    end
endmodule
"""


def _render_fir_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    in_w: int = params["in_w"]
    coeff_w: int = params["coeff_w"]
    n_taps: int = params["n_taps"]
    half_coeffs: list[int] = params["half_coeffs"]
    out_w: int = params["out_w"]
    round_shift: int = params["round_shift"]

    half = n_taps // 2
    pre_w = in_w + 1
    prod_w = pre_w + coeff_w
    sum_w = prod_w + max(2, half.bit_length()) + 1
    no_round = "fir_missing_round" in bug_tags
    no_sat = "fir_no_saturation" in bug_tags
    asym_bug = "fir_asymmetric_bug" in bug_tags

    ports = _fir_ports(in_w, out_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    lines = header + [
        f"    reg [{in_w - 1}:0] dl [0:{n_taps - 1}];",
        f"    reg signed [{sum_w - 1}:0] sum_r;",
        "    reg v1_r;",
        "",
    ]
    # Current tap vector uses x_in as tap 0, dl[0..n_taps-2] as taps 1..n_taps-1
    for k in range(half):
        left_sig = "x_in" if k == 0 else f"dl[{k - 1}]"
        right_idx = (n_taps - 2 - k) if (not asym_bug or k != 0) else max(0, n_taps - 3)
        right_sig = f"dl[{right_idx}]"
        cval = half_coeffs[k]
        c_lit = f"-{coeff_w}'sd{abs(cval)}" if cval < 0 else f"{coeff_w}'sd{cval}"
        lines.append(
            f"    wire signed [{pre_w - 1}:0] pre_{k} = $signed({{{left_sig}[{in_w - 1}], {left_sig}}}) + $signed({{{right_sig}[{in_w - 1}], {right_sig}}});"
        )
        lines.append(f"    wire signed [{prod_w - 1}:0] prod_{k} = pre_{k} * $signed({c_lit});")

    sum_terms = " + ".join(
        f"$signed({{{{{sum_w - prod_w}{{prod_{k}[{prod_w - 1}]}}}}, prod_{k}}})" for k in range(half)
    )
    rnd_const = (1 << (round_shift - 1)) if (round_shift > 0 and not no_round) else 0
    max_pos = (1 << (out_w - 1)) - 1
    min_neg = 1 << (out_w - 1)
    max_wide = f"{{{{{sum_w - out_w}{{1'b0}}}}, {out_w}'h{max_pos:x}}}"
    min_wide = f"{{{{{sum_w - out_w}{{1'b1}}}}, {out_w}'h{min_neg:x}}}"

    lines += [
        f"    wire signed [{sum_w - 1}:0] comb_sum = {sum_terms};",
        f"    wire signed [{sum_w - 1}:0] rounded_sum = sum_r + $signed({sum_w}'d{rnd_const});",
        f"    wire signed [{sum_w - 1}:0] shifted_sum = rounded_sum >>> {round_shift};",
        f"    wire signed [{sum_w - 1}:0] max_out = $signed({max_wide});",
        f"    wire signed [{sum_w - 1}:0] min_out = $signed({min_wide});",
        f"    wire [{out_w - 1}:0] sat_out = {'shifted_sum[' + str(out_w - 1) + ':0]' if no_sat else f"(shifted_sum > max_out) ? {out_w}'h{max_pos:x} : ((shifted_sum < min_out) ? {out_w}'h{min_neg:x} : shifted_sum[{out_w - 1}:0])"};",
        "",
        "    integer k;",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        f"            for (k = 0; k < {n_taps}; k = k + 1) dl[k] <= {in_w}'d0;",
        f"            sum_r     <= {sum_w}'sd0;",
        "            v1_r      <= 1'b0;",
        "            valid_out <= 1'b0;",
        f"            y_out     <= {out_w}'d0;",
        "        end else begin",
        "            v1_r <= valid_in;",
        "            if (valid_in) begin",
        "                dl[0] <= x_in;",
        f"                for (k = 1; k < {n_taps}; k = k + 1) dl[k] <= dl[k - 1];",
        "                sum_r <= comb_sum;",
        "            end",
        "            valid_out <= v1_r;",
        "            if (v1_r) begin",
        "                y_out <= sat_out;",
        "            end",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_fir_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    in_w: int = params["in_w"]
    n_taps: int = params["n_taps"]
    half_coeffs: list[int] = params["half_coeffs"]
    full_coeffs = half_coeffs + list(reversed(half_coeffs))
    out_w: int = params["out_w"]
    round_shift: int = params["round_shift"]
    max_s = (1 << (out_w - 1)) - 1
    min_s = -(1 << (out_w - 1))
    rnd_const = (1 << (round_shift - 1)) if round_shift > 0 else 0

    coeff_init = "\n        ".join(
        f"coeffs[{i}] = {'-' if c < 0 else ''}64'sd{abs(c)};" for i, c in enumerate(full_coeffs)
    )
    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                  clk = 1'b0;
    reg                  rst = 1'b1;
    reg                  valid_in = 1'b0;
    reg  [{in_w - 1}:0]  x_in = {in_w}'d0;
    wire                 valid_out;
    wire [{out_w - 1}:0] y_out;

    {module_name} dut (
        .clk(clk), .rst(rst), .valid_in(valid_in), .x_in(x_in),
        .valid_out(valid_out), .y_out(y_out)
    );

    always #5 clk = ~clk;

    reg signed [63:0] coeffs [0:{n_taps - 1}];
    reg signed [63:0] ref_dl [0:{n_taps - 1}];
    reg signed [63:0] s1_sum = 0, exp_y = 0;
    reg v1 = 0, v2 = 0;

    integer cycle_idx = 0, checks = 0, mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task step_cycle(input r_i, input vi_i, input [{in_w - 1}:0] x_i);
        integer k;
        reg signed [63:0] xs, acc, sh;
        begin
            rst = r_i; valid_in = vi_i; x_in = x_i;
            @(posedge clk);
            #1;
            if (r_i) begin
                for (k = 0; k < {n_taps}; k = k + 1) ref_dl[k] = 64'sd0;
                s1_sum = 0; v1 = 0; v2 = 0; exp_y = 0;
            end else begin
                v2 = v1;
                if (v1) begin
                    sh = (s1_sum + 64'sd{rnd_const}) >>> {round_shift};
                    if (sh > 64'sd{max_s}) exp_y = 64'sd{max_s};
                    else if (sh < -64'sd{abs(min_s)}) exp_y = -64'sd{abs(min_s)};
                    else exp_y = sh;
                end
                v1 = vi_i;
                if (vi_i) begin
                    xs = {{{{{64 - in_w}{{x_i[{in_w - 1}]}}}}, x_i}};
                    acc = xs * coeffs[0];
                    for (k = 1; k < {n_taps}; k = k + 1) acc = acc + ref_dl[k - 1] * coeffs[k];
                    for (k = {n_taps - 1}; k >= 1; k = k - 1) ref_dl[k] = ref_dl[k - 1];
                    ref_dl[0] = xs;
                    s1_sum = acc;
                end
            end
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (valid_out !== v2 || (v2 && y_out !== exp_y[{out_w - 1}:0])) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,vi=%0b,x=0x%0h expected=vo=%0b,y=0x%0h got=vo=%0b,y=0x%0h",
                        cycle_idx, r_i, vi_i, x_i, v2, exp_y[{out_w - 1}:0], valid_out, y_out);
                end
            end
        end
    endtask

    integer i;
    initial begin
        {coeff_init}
        step_cycle(1'b1, 1'b0, {in_w}'d0);
        step_cycle(1'b1, 1'b1, {in_w}'d1);
        // Impulse response + saturation extremes
        step_cycle(1'b0, 1'b1, {in_w}'h{(1 << (in_w - 1)) - 1:x});
        for (i = 0; i < {n_taps + 2}; i = i + 1) step_cycle(1'b0, 1'b1, {in_w}'h{(1 << (in_w - 1)) - 1:x});
        for (i = 0; i < {n_taps + 2}; i = i + 1) step_cycle(1'b0, 1'b1, {in_w}'h{1 << (in_w - 1):x});
        // Randomized stress
        for (i = 0; i < 150; i = i + 1) begin
            lfsr = next_rng(lfsr);
            step_cycle(1'b0, (lfsr[1:0] != 2'b00), lfsr[{in_w - 1}:0]);
        end
        step_cycle(1'b0, 1'b0, {in_w}'d0);
        step_cycle(1'b0, 1'b0, {in_w}'d0);
        if (mismatches == 0) $display("PASS total_cycles=%0d checks=%0d", cycle_idx, checks);
        else $display("FAIL mismatches=%0d total_cycles=%0d checks=%0d", mismatches, cycle_idx, checks);
        $finish;
    end
endmodule
"""


def _render_alu_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    data_w: int = params["data_w"]
    pipe_stages: int = params["pipe_stages"]
    sh_w = (data_w - 1).bit_length()
    max_pos = (1 << (data_w - 1)) - 1
    min_neg = 1 << (data_w - 1)

    bug_asr = "alu_logical_not_arith_shr" in bug_tags
    bug_sat = "alu_wrap_instead_of_sat" in bug_tags
    bug_rot = "alu_wrong_rotate" in bug_tags

    ports = _alu_ports(data_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    asr_expr = "a >> shamt" if bug_asr else "$signed(a) >>> shamt"
    rol_expr = "a << shamt" if bug_rot else f"((shamt == {sh_w}'d0) ? a : ((a << shamt) | (a >> inv_shamt)))"
    ror_expr = "a >> shamt" if bug_rot else f"((shamt == {sh_w}'d0) ? a : ((a >> shamt) | (a << inv_shamt)))"

    lines = header + [
        f"    wire [{sh_w - 1}:0] shamt = b[{sh_w - 1}:0];",
        f"    wire [{sh_w - 1}:0] inv_shamt = {sh_w}'d0 - shamt;",
        f"    wire signed [{data_w}:0] add_wide = $signed({{a[{data_w - 1}], a}}) + $signed({{b[{data_w - 1}], b}});",
        f"    wire signed [{data_w}:0] sub_wide = $signed({{a[{data_w - 1}], a}}) - $signed({{b[{data_w - 1}], b}});",
        f"    wire signed [{data_w}:0] max_s = $signed({{1'b0, {data_w}'h{max_pos:x}}});",
        f"    wire signed [{data_w}:0] min_s = $signed({{1'b1, {data_w}'h{min_neg:x}}});",
        "    wire add_ovf_hi = (add_wide > max_s);",
        "    wire add_ovf_lo = (add_wide < min_s);",
        "    wire sub_ovf_hi = (sub_wide > max_s);",
        "    wire sub_ovf_lo = (sub_wide < min_s);",
        "",
        f"    reg [{data_w - 1}:0] comb_res;",
        "    reg                  comb_ovf;",
        "    always @(*) begin",
        f"        comb_res = {data_w}'d0;",
        "        comb_ovf = 1'b0;",
        "        case (op)",
        "            3'd0: begin",
        f"                comb_ovf = {"1'b0" if bug_sat else '(add_ovf_hi || add_ovf_lo)'};",
        f"                comb_res = {'add_wide[' + str(data_w - 1) + ':0]' if bug_sat else f"(add_ovf_hi ? {data_w}'h{max_pos:x} : (add_ovf_lo ? {data_w}'h{min_neg:x} : add_wide[{data_w - 1}:0]))"};",
        "            end",
        "            3'd1: begin",
        f"                comb_ovf = {"1'b0" if bug_sat else '(sub_ovf_hi || sub_ovf_lo)'};",
        f"                comb_res = {'sub_wide[' + str(data_w - 1) + ':0]' if bug_sat else f"(sub_ovf_hi ? {data_w}'h{max_pos:x} : (sub_ovf_lo ? {data_w}'h{min_neg:x} : sub_wide[{data_w - 1}:0]))"};",
        "            end",
        "            3'd2: comb_res = a << shamt;",
        "            3'd3: comb_res = a >> shamt;",
        f"            3'd4: comb_res = {asr_expr};",
        f"            3'd5: comb_res = {rol_expr};",
        f"            3'd6: comb_res = {ror_expr};",
        "            3'd7: comb_res = a ^ b;",
        f"            default: comb_res = {data_w}'d0;",
        "        endcase",
        "    end",
        "",
    ]
    if pipe_stages == 2:
        lines += [
            "    reg                  v1_r;",
            f"    reg [{data_w - 1}:0] r1_r;",
            "    reg                  o1_r;",
        ]
    lines += [
        "    always @(posedge clk) begin",
        "        if (rst) begin",
    ]
    if pipe_stages == 2:
        lines += [
            "            v1_r      <= 1'b0;",
            f"            r1_r      <= {data_w}'d0;",
            "            o1_r      <= 1'b0;",
        ]
    lines += [
        "            valid_out <= 1'b0;",
        f"            result    <= {data_w}'d0;",
        "            overflow  <= 1'b0;",
        "        end else begin",
    ]
    if pipe_stages == 1:
        lines += [
            "            valid_out <= valid_in;",
            "            if (valid_in) begin",
            "                result   <= comb_res;",
            "                overflow <= comb_ovf;",
            "            end",
        ]
    else:
        lines += [
            "            v1_r <= valid_in;",
            "            if (valid_in) begin",
            "                r1_r <= comb_res;",
            "                o1_r <= comb_ovf;",
            "            end",
            "            valid_out <= v1_r;",
            "            if (v1_r) begin",
            "                result   <= r1_r;",
            "                overflow <= o1_r;",
            "            end",
        ]
    lines += [
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_alu_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    data_w: int = params["data_w"]
    pipe_stages: int = params["pipe_stages"]
    sh_w = (data_w - 1).bit_length()
    max_s = (1 << (data_w - 1)) - 1
    min_s = -(1 << (data_w - 1))

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                  clk = 1'b0;
    reg                  rst = 1'b1;
    reg                  valid_in = 1'b0;
    reg  [2:0]           op = 3'd0;
    reg  [{data_w - 1}:0] a = {data_w}'d0;
    reg  [{data_w - 1}:0] b = {data_w}'d0;
    wire                 valid_out;
    wire [{data_w - 1}:0] result;
    wire                 overflow;

    {module_name} dut (
        .clk(clk), .rst(rst), .valid_in(valid_in), .op(op), .a(a), .b(b),
        .valid_out(valid_out), .result(result), .overflow(overflow)
    );

    always #5 clk = ~clk;

    reg v1 = 0, v2 = 0, o1 = 0, o2 = 0;
    reg [{data_w - 1}:0] r1 = 0, r2 = 0;
    integer cycle_idx = 0, checks = 0, mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task step_cycle(input r_i, input vi_i, input [2:0] op_i, input [{data_w - 1}:0] a_i, input [{data_w - 1}:0] b_i);
        reg signed [63:0] as_v, bs_v, sm;
        reg [{data_w - 1}:0] cr;
        reg co;
        reg [{sh_w - 1}:0] sh;
        reg [{2 * data_w - 1}:0] dl, dr;
        reg ev, eo;
        reg [{data_w - 1}:0] er;
        begin
            rst = r_i; valid_in = vi_i; op = op_i; a = a_i; b = b_i;
            @(posedge clk);
            #1;
            if (r_i) begin
                v1 = 0; r1 = 0; o1 = 0; v2 = 0; r2 = 0; o2 = 0;
            end else begin
                v2 = v1; if (v1) begin r2 = r1; o2 = o1; end
                v1 = vi_i;
                if (vi_i) begin
                    sh = b_i[{sh_w - 1}:0];
                    as_v = {{{{{64 - data_w}{{a_i[{data_w - 1}]}}}}, a_i}};
                    bs_v = {{{{{64 - data_w}{{b_i[{data_w - 1}]}}}}, b_i}};
                    co = 1'b0; cr = {data_w}'d0;
                    case (op_i)
                        3'd0: begin
                            sm = as_v + bs_v;
                            if (sm > 64'sd{max_s}) begin cr = {data_w}'h{max_s:x}; co = 1'b1; end
                            else if (sm < -64'sd{abs(min_s)}) begin cr = {data_w}'h{1 << (data_w - 1):x}; co = 1'b1; end
                            else cr = sm[{data_w - 1}:0];
                        end
                        3'd1: begin
                            sm = as_v - bs_v;
                            if (sm > 64'sd{max_s}) begin cr = {data_w}'h{max_s:x}; co = 1'b1; end
                            else if (sm < -64'sd{abs(min_s)}) begin cr = {data_w}'h{1 << (data_w - 1):x}; co = 1'b1; end
                            else cr = sm[{data_w - 1}:0];
                        end
                        3'd2: cr = a_i << sh;
                        3'd3: cr = a_i >> sh;
                        3'd4: cr = $signed(a_i) >>> sh;
                        3'd5: begin dl = {{a_i, a_i}} << sh; cr = dl[{2 * data_w - 1}:{data_w}]; end
                        3'd6: begin dr = {{a_i, a_i}} >> sh; cr = dr[{data_w - 1}:0]; end
                        3'd7: cr = a_i ^ b_i;
                    endcase
                    r1 = cr; o1 = co;
                end
            end
            ev = ({pipe_stages} == 1) ? v1 : v2;
            er = ({pipe_stages} == 1) ? r1 : r2;
            eo = ({pipe_stages} == 1) ? o1 : o2;
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (valid_out !== ev || (ev && (result !== er || overflow !== eo))) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,vi=%0b,op=%0d,a=0x%0h,b=0x%0h expected=vo=%0b,res=0x%0h,ovf=%0b got=vo=%0b,res=0x%0h,ovf=%0b",
                        cycle_idx, r_i, vi_i, op_i, a_i, b_i, ev, er, eo, valid_out, result, overflow);
                end
            end
        end
    endtask

    integer i;
    initial begin
        step_cycle(1'b1, 1'b0, 3'd0, {data_w}'d0, {data_w}'d0);
        // Directed corner cases for all 8 ops
        step_cycle(1'b0, 1'b1, 3'd0, {data_w}'h{max_s:x}, {data_w}'d5);
        step_cycle(1'b0, 1'b1, 3'd0, {data_w}'h{1 << (data_w - 1):x}, {data_w}'h{1 << (data_w - 1):x});
        step_cycle(1'b0, 1'b1, 3'd1, {data_w}'h{1 << (data_w - 1):x}, {data_w}'d7);
        step_cycle(1'b0, 1'b1, 3'd4, {data_w}'h{(1 << (data_w - 1)) | 0x2A:x}, {data_w}'d3);
        step_cycle(1'b0, 1'b1, 3'd5, {data_w}'h{(1 << (data_w - 1)) | 0x5:x}, {data_w}'d2);
        step_cycle(1'b0, 1'b1, 3'd6, {data_w}'h3, {data_w}'d2);
        for (i = 0; i < 160; i = i + 1) begin
            lfsr = next_rng(lfsr);
            step_cycle(1'b0, (lfsr[1:0] != 2'b00), lfsr[4:2], lfsr[{data_w - 1}:0], lfsr[31:{32 - data_w}]);
        end
        step_cycle(1'b0, 1'b0, 3'd0, {data_w}'d0, {data_w}'d0);
        step_cycle(1'b0, 1'b0, 3'd0, {data_w}'d0, {data_w}'d0);
        if (mismatches == 0) $display("PASS total_cycles=%0d checks=%0d", cycle_idx, checks);
        else $display("FAIL mismatches=%0d total_cycles=%0d checks=%0d", mismatches, cycle_idx, checks);
        $finish;
    end
endmodule
"""


def enumerate_param_space() -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    # Sat-MAC: 3 * 2 * 2 * 2 = 24
    for in_w, acc_w in ((8, 20), (8, 24), (12, 24), (12, 28), (16, 32)):
        for signed_mode in (False, True):
            for pipe_stages in (2, 3):
                grid.append(
                    {
                        "dsp_kind": "sat_mac",
                        "in_w": in_w,
                        "acc_w": acc_w,
                        "signed_mode": signed_mode,
                        "pipe_stages": pipe_stages,
                    }
                )
    # Sym-FIR: 14 configurations
    fir_presets = (
        (8, 8, 4, [13, 47], 16, 4),
        (8, 8, 4, [-9, 53], 16, 5),
        (8, 8, 4, [21, -39], 16, 4),
        (8, 8, 6, [-7, 21, 59], 16, 5),
        (8, 8, 6, [11, -19, 63], 16, 6),
        (8, 8, 6, [5, 29, 41], 16, 5),
        (8, 10, 8, [-5, 17, -31, 79], 18, 6),
        (8, 10, 8, [9, -25, 43, 87], 18, 7),
        (12, 8, 4, [15, 49], 20, 5),
        (12, 8, 4, [-13, 55], 20, 6),
        (12, 8, 6, [-11, 29, 61], 20, 6),
        (12, 8, 6, [17, -27, 51], 20, 5),
        (12, 10, 8, [7, -23, 45, 91], 20, 7),
        (12, 10, 8, [-15, 33, -49, 103], 20, 6),
    )
    for in_w, cw, nt, hc, ow, rs in fir_presets:
        grid.append(
            {
                "dsp_kind": "sym_fir",
                "in_w": in_w,
                "coeff_w": cw,
                "n_taps": nt,
                "half_coeffs": hc,
                "out_w": ow,
                "round_shift": rs,
            }
        )
    # Barrel ALU: 8 configurations
    for data_w in (8, 16, 32):
        for pipe_stages in (1, 2):
            grid.append({"dsp_kind": "barrel_alu", "data_w": data_w, "pipe_stages": pipe_stages})
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["sat_mac", "sym_fir", "barrel_alu"])
    if kind == "sat_mac":
        in_w = rng.choice([8, 10, 12, 16])
        acc_w = max(2 * in_w + 2, rng.choice([20, 24, 28, 32]))
        return {
            "dsp_kind": "sat_mac",
            "in_w": in_w,
            "acc_w": acc_w,
            "signed_mode": rng.choice([False, True]),
            "pipe_stages": rng.choice([2, 3]),
        }
    if kind == "sym_fir":
        n_taps = rng.choice([4, 6, 8])
        half_coeffs = [rng.choice([-1, 1]) * rng.randint(5, 60) for _ in range(n_taps // 2)]
        in_w = rng.choice([8, 12])
        return {
            "dsp_kind": "sym_fir",
            "in_w": in_w,
            "coeff_w": 8,
            "n_taps": n_taps,
            "half_coeffs": half_coeffs,
            "out_w": 16 if in_w == 8 else 20,
            "round_shift": rng.choice([4, 5, 6]),
        }
    return {
        "dsp_kind": "barrel_alu",
        "data_w": rng.choice([8, 16, 32]),
        "pipe_stages": rng.choice([1, 2]),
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
    kind: str = params["dsp_kind"]
    if kind == "sat_mac":
        in_w: int = params["in_w"]
        acc_w: int = params["acc_w"]
        signed_mode: bool = params["signed_mode"]
        pipe_stages: int = params["pipe_stages"]
        module_name = f"sat_mac_{'s' if signed_mode else 'u'}{in_w}_a{acc_w}_p{pipe_stages}"
        ports = _mac_ports(in_w, acc_w)
        gold_rtl = _render_mac_rtl(module_name, params)
        bug_tags: tuple[str, ...] = ()
        if mode == "design_from_spec":
            starter_code = build_stub_rtl(module_name, ports)
        else:
            n_bugs = 2 if difficulty == "hard" else 1
            bug_tags = tuple(sorted(rng.sample(list(MAC_BUGS), n_bugs)))
            starter_code = _render_mac_rtl(module_name, params, bug_tags=bug_tags)
        testbench_sv = _render_mac_tb(module_name, params, rng.randint(1, 0x7FFFFFFE))
        title = f"Pipelined Saturating MAC ({'Signed' if signed_mode else 'Unsigned'} {in_w}-bit -> {acc_w}-bit, {pipe_stages}-stage)"
        rng_desc = (
            f"signed two's-complement range `[-(2^{acc_w - 1}), 2^{acc_w - 1} - 1]`"
            if signed_mode
            else f"unsigned range `[0, 2^{acc_w} - 1]`"
        )
        spec_bullets = [
            "Synchronous active-high reset `rst` clears all pipeline registers, accumulator, `valid_out`, `acc_out`, and `sat_flag`.",
            f"Exact `{pipe_stages}`-cycle pipeline latency from `(valid_in, clear_acc, a, b)` to `(valid_out, acc_out, sat_flag)`.",
            f"Stage 1 registers the `{2 * in_w}`-bit {'signed' if signed_mode else 'unsigned'} product `a * b` alongside pipelined `valid_in` and `clear_acc`.",
            f"Stage 2 adds the product to `0` if pipelined `clear_acc == 1`, else to the previous accumulator, saturating to {rng_desc} and setting `sat_flag = 1` iff clamping occurred on that beat.",
            (
                "Stage 3 registers `(valid_out, acc_out, sat_flag)`."
                if pipe_stages == 3
                else "Stage 2 outputs `(valid_out, acc_out, sat_flag)` directly."
            ),
        ]
    elif kind == "sym_fir":
        in_w = params["in_w"]
        n_taps: int = params["n_taps"]
        half_coeffs: list[int] = params["half_coeffs"]
        out_w: int = params["out_w"]
        round_shift: int = params["round_shift"]
        full_coeffs = half_coeffs + list(reversed(half_coeffs))
        module_name = f"sym_fir_{n_taps}t_{in_w}to{out_w}_r{round_shift}"
        ports = _fir_ports(in_w, out_w)
        gold_rtl = _render_fir_rtl(module_name, params)
        bug_tags = ()
        if mode == "design_from_spec":
            starter_code = build_stub_rtl(module_name, ports)
        else:
            n_bugs = 2 if difficulty == "hard" else 1
            bug_tags = tuple(sorted(rng.sample(list(FIR_BUGS), n_bugs)))
            starter_code = _render_fir_rtl(module_name, params, bug_tags=bug_tags)
        testbench_sv = _render_fir_tb(module_name, params, rng.randint(1, 0x7FFFFFFE))
        title = f"Symmetric {n_taps}-Tap FIR Filter ({in_w}-bit -> {out_w}-bit, round_shift={round_shift})"
        spec_bullets = [
            "Synchronous active-high reset `rst` clears the sample delay line, pipeline registers, `valid_out`, and `y_out`.",
            f"Signed `{in_w}`-bit input `x_in`; delay line shifts ONLY on cycles with `valid_in == 1`.",
            f"Symmetric signed tap coefficients `h[0..{n_taps - 1}] = {full_coeffs}` (exploiting pre-adder symmetry `(x[k] + x[N-1-k]) * h[k]`).",
            f"2-cycle pipeline latency: Stage 1 registers the exact signed MAC sum; Stage 2 adds round-half-up bias `1 << ({round_shift} - 1)` = `{1 << (round_shift - 1)}`, performs arithmetic right shift `>>> {round_shift}`, and saturates to signed `{out_w}`-bit `y_out`.",
        ]
    else:
        data_w: int = params["data_w"]
        pipe_stages = params["pipe_stages"]
        sh_w = (data_w - 1).bit_length()
        module_name = f"barrel_alu_{data_w}b_p{pipe_stages}"
        ports = _alu_ports(data_w)
        gold_rtl = _render_alu_rtl(module_name, params)
        bug_tags = ()
        if mode == "design_from_spec":
            starter_code = build_stub_rtl(module_name, ports)
        else:
            n_bugs = 2 if difficulty == "hard" else 1
            bug_tags = tuple(sorted(rng.sample(list(ALU_BUGS), n_bugs)))
            starter_code = _render_alu_rtl(module_name, params, bug_tags=bug_tags)
        testbench_sv = _render_alu_tb(module_name, params, rng.randint(1, 0x7FFFFFFE))
        title = f"Pipelined Barrel-Shifter & Saturating ALU ({data_w}-bit, {pipe_stages}-stage)"
        spec_bullets = [
            "Synchronous active-high reset `rst` clears all pipeline registers, `valid_out`, `result`, and `overflow`.",
            f"Exact `{pipe_stages}`-cycle pipeline latency from `(valid_in, op, a, b)` to `(valid_out, result, overflow)`.",
            f"Shift/rotate amount is `shamt = b[{sh_w - 1}:0]`.",
            "Operations: `0`=saturating signed `a + b` (`overflow=1` on clamp), `1`=saturating signed `a - b` (`overflow=1` on clamp), `2`=logical shift left `a << shamt`, `3`=logical shift right `a >> shamt`, `4`=arithmetic shift right `$signed(a) >>> shamt`, `5`=rotate left by `shamt`, `6`=rotate right by `shamt`, `7`=`a ^ b`. For `op` 2..7, `overflow = 0`.",
        ]

    prompt = build_prompt(
        title=title,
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
