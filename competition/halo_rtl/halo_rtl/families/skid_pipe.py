"""Family 2: Parameterized Valid/Ready Skid Buffer & Width Converter (upsizer/downsizer)."""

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

FAMILY_NAME = "skid_pipe"

SKID_BUGS = ("skid_drop_on_stall", "skid_dup_beat", "skid_missing_rst_valid")
UPSIZER_BUGS = ("upsizer_wrong_endian", "upsizer_stale_upper_keep", "upsizer_drop_last")
DOWNSIZER_BUGS = ("downsizer_early_last", "downsizer_wrong_endian", "downsizer_ready_stall_bug")


def _ports(variant: str, in_w: int, out_w: int, *, has_keep: bool = True, has_last: bool = True) -> list[Port]:
    in_b = in_w // 8
    out_b = out_w // 8
    m_is_reg = variant in ("skid", "upsizer")
    ports = [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("s_valid", "input", 1),
        Port("s_ready", "output", 1, is_reg=False),
        Port("s_data", "input", in_w),
    ]
    if has_keep:
        ports.append(Port("s_keep", "input", in_b))
    if has_last:
        ports.append(Port("s_last", "input", 1))
    ports += [
        Port("m_valid", "output", 1, is_reg=m_is_reg),
        Port("m_ready", "input", 1),
        Port("m_data", "output", out_w, is_reg=m_is_reg),
    ]
    if has_keep:
        ports.append(Port("m_keep", "output", out_b, is_reg=m_is_reg))
    if has_last:
        ports.append(Port("m_last", "output", 1, is_reg=m_is_reg))
    return ports


def _render_skid_rtl(module_name: str, data_w: int, has_keep: bool, has_last: bool, bug_tags: tuple[str, ...]) -> str:
    keep_w = data_w // 8
    ports = _ports("skid", data_w, data_w, has_keep=has_keep, has_last=has_last)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    drop_bug = "skid_drop_on_stall" in bug_tags
    dup_bug = "skid_dup_beat" in bug_tags
    rst_bug = "skid_missing_rst_valid" in bug_tags

    lines = header + [
        "    reg                 skid_valid;",
        f"    reg  [{data_w - 1}:0] skid_data;",
    ]
    if has_keep:
        lines.append(f"    reg  [{keep_w - 1}:0] skid_keep;")
    if has_last:
        lines.append("    reg                 skid_last;")
    lines += [
        "",
        "    assign s_ready = !skid_valid;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            m_valid    <= 1'b0;",
        f"            m_data     <= {data_w}'d0;",
    ]
    if has_keep:
        lines.append(f"            m_keep     <= {keep_w}'d0;")
    if has_last:
        lines.append("            m_last     <= 1'b0;")
    if not rst_bug:
        lines.append("            skid_valid <= 1'b0;")
    lines.append(f"            skid_data  <= {data_w}'d0;")
    if has_keep:
        lines.append(f"            skid_keep  <= {keep_w}'d0;")
    if has_last:
        lines.append("            skid_last  <= 1'b0;")
    lines += [
        "        end else begin",
        "            if (!m_valid || m_ready) begin",
        "                if (skid_valid) begin",
        "                    m_valid    <= 1'b1;",
        "                    m_data     <= skid_data;",
    ]
    if has_keep:
        lines.append("                    m_keep     <= skid_keep;")
    if has_last:
        lines.append("                    m_last     <= skid_last;")
    if not dup_bug:
        lines.append("                    skid_valid <= 1'b0;")
    lines += [
        "                end else if (s_valid) begin",
        "                    m_valid <= 1'b1;",
        "                    m_data  <= s_data;",
    ]
    if has_keep:
        lines.append("                    m_keep  <= s_keep;")
    if has_last:
        lines.append("                    m_last  <= s_last;")
    lines += [
        "                end else begin",
        "                    m_valid <= 1'b0;",
        "                end",
        "            end else if (s_valid && !skid_valid) begin",
    ]
    if drop_bug:
        lines.append("                m_data     <= s_data;")
        if has_keep:
            lines.append("                m_keep     <= s_keep;")
        if has_last:
            lines.append("                m_last     <= s_last;")
    else:
        lines += [
            "                skid_valid <= 1'b1;",
            "                skid_data  <= s_data;",
        ]
        if has_keep:
            lines.append("                skid_keep  <= s_keep;")
        if has_last:
            lines.append("                skid_last  <= s_last;")
    lines += [
        "            end",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_upsizer_rtl(module_name: str, in_w: int, ratio: int, big_endian: bool, bug_tags: tuple[str, ...]) -> str:
    out_w = in_w * ratio
    in_b = in_w // 8
    out_b = in_b * ratio
    lane_w = (ratio - 1).bit_length()
    ports = _ports("upsizer", in_w, out_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    eff_be = (not big_endian) if ("upsizer_wrong_endian" in bug_tags) else big_endian
    stale_keep = "upsizer_stale_upper_keep" in bug_tags
    drop_last = "upsizer_drop_last" in bug_tags

    lines = header + [
        f"    reg [{out_w - 1}:0] acc_data;",
        f"    reg [{out_b - 1}:0] acc_keep;",
        f"    reg [{lane_w - 1}:0] lane;",
        "",
        "    assign s_ready = (!m_valid) || m_ready;",
        "",
        f"    reg [{out_w - 1}:0] next_data;",
        f"    reg [{out_b - 1}:0] next_keep;",
        "    always @(*) begin",
        "        next_data = acc_data;",
        "        next_keep = acc_keep;",
        "        case (lane)",
    ]
    for k in range(ratio):
        pos = (ratio - 1 - k) if eff_be else k
        d_lo = pos * in_w
        d_hi = d_lo + in_w - 1
        b_lo = pos * in_b
        b_hi = b_lo + in_b - 1
        lines.append(f"            {lane_w}'d{k}: begin")
        lines.append(f"                next_data[{d_hi}:{d_lo}] = s_data;")
        lines.append(f"                next_keep[{b_hi}:{b_lo}] = s_keep;")
        lines.append("            end")
    lines += [
        "            default: begin",
        "                next_data = acc_data;",
        "                next_keep = acc_keep;",
        "            end",
        "        endcase",
        "    end",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        f"            acc_data <= {out_w}'d0;",
        f"            acc_keep <= {out_b}'d0;",
        f"            lane     <= {lane_w}'d0;",
        "            m_valid  <= 1'b0;",
        f"            m_data   <= {out_w}'d0;",
        f"            m_keep   <= {out_b}'d0;",
        "            m_last   <= 1'b0;",
        "        end else begin",
        "            if (m_valid && m_ready) begin",
        "                m_valid <= 1'b0;",
        "            end",
        "            if (s_valid && s_ready) begin",
        f"                if (s_last || (lane == {lane_w}'d{ratio - 1})) begin",
        "                    m_valid  <= 1'b1;",
        "                    m_data   <= next_data;",
        "                    m_keep   <= next_keep;",
        f"                    m_last   <= {"1'b0" if drop_last else 's_last'};",
        f"                    lane     <= {lane_w}'d0;",
        f"                    acc_data <= {out_w}'d0;",
    ]
    if not stale_keep:
        lines.append(f"                    acc_keep <= {out_b}'d0;")
    else:
        lines.append("                    acc_keep <= next_keep;")
    lines += [
        "                end else begin",
        "                    acc_data <= next_data;",
        "                    acc_keep <= next_keep;",
        f"                    lane     <= lane + {lane_w}'d1;",
        "                end",
        "            end",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_downsizer_rtl(
    module_name: str, out_w: int, ratio: int, big_endian: bool, bug_tags: tuple[str, ...]
) -> str:
    in_w = out_w * ratio
    out_b = out_w // 8
    in_b = out_b * ratio
    lane_w = (ratio - 1).bit_length()
    ports = _ports("downsizer", in_w, out_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    early_last = "downsizer_early_last" in bug_tags
    eff_be = (not big_endian) if ("downsizer_wrong_endian" in bug_tags) else big_endian
    stall_bug = "downsizer_ready_stall_bug" in bug_tags

    s_ready_expr = (
        f"!buf_valid || (lane == {lane_w}'d{ratio - 1})"
        if stall_bug
        else f"!buf_valid || (m_ready && (lane == {lane_w}'d{ratio - 1}))"
    )
    m_last_expr = (
        "buf_valid && buf_last" if early_last else f"buf_valid && buf_last && (lane == {lane_w}'d{ratio - 1})"
    )

    lines = header + [
        "    reg                 buf_valid;",
        f"    reg  [{in_w - 1}:0] buf_data;",
        f"    reg  [{in_b - 1}:0] buf_keep;",
        "    reg                 buf_last;",
        f"    reg  [{lane_w - 1}:0] lane;",
        "",
        f"    assign s_ready = {s_ready_expr};",
        "    assign m_valid = buf_valid;",
        f"    assign m_last  = {m_last_expr};",
        "",
        f"    reg [{out_w - 1}:0] sel_data;",
        f"    reg [{out_b - 1}:0] sel_keep;",
        "    always @(*) begin",
        f"        sel_data = {out_w}'d0;",
        f"        sel_keep = {out_b}'d0;",
        "        case (lane)",
    ]
    for k in range(ratio):
        pos = (ratio - 1 - k) if eff_be else k
        d_lo = pos * out_w
        d_hi = d_lo + out_w - 1
        b_lo = pos * out_b
        b_hi = b_lo + out_b - 1
        lines.append(f"            {lane_w}'d{k}: begin")
        lines.append(f"                sel_data = buf_data[{d_hi}:{d_lo}];")
        lines.append(f"                sel_keep = buf_keep[{b_hi}:{b_lo}];")
        lines.append("            end")
    lines += [
        "            default: begin",
        f"                sel_data = {out_w}'d0;",
        f"                sel_keep = {out_b}'d0;",
        "            end",
        "        endcase",
        "    end",
        "    assign m_data = sel_data;",
        "    assign m_keep = sel_keep;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            buf_valid <= 1'b0;",
        f"            buf_data  <= {in_w}'d0;",
        f"            buf_keep  <= {in_b}'d0;",
        "            buf_last  <= 1'b0;",
        f"            lane      <= {lane_w}'d0;",
        "        end else begin",
        "            if (s_valid && s_ready) begin",
        "                buf_valid <= 1'b1;",
        "                buf_data  <= s_data;",
        "                buf_keep  <= s_keep;",
        "                buf_last  <= s_last;",
        f"                lane      <= {lane_w}'d0;",
        "            end else if (buf_valid && m_ready) begin",
        f"                if (lane == {lane_w}'d{ratio - 1}) begin",
        "                    buf_valid <= 1'b0;",
        f"                    lane      <= {lane_w}'d0;",
        "                end else begin",
        f"                    lane <= lane + {lane_w}'d1;",
        "                end",
        "            end",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    variant: str = params["variant"]
    in_w: int = params["in_w"]
    ratio: int = params["ratio"]
    has_keep: bool = params.get("has_keep", True)
    has_last: bool = params.get("has_last", True)
    big_endian: bool = params.get("big_endian", False)

    if variant == "skid":
        s_w, m_w = in_w, in_w
    elif variant == "upsizer":
        s_w, m_w = in_w, in_w * ratio
    else:
        s_w, m_w = in_w * ratio, in_w
    s_b = s_w // 8
    m_b = m_w // 8

    keep_conn = "        .s_keep(s_keep), .m_keep(m_keep)," if has_keep else ""
    last_conn = "        .s_last(s_last), .m_last(m_last)," if has_last else ""
    keep_check = "|| (m_keep !== ref_m_keep)" if has_keep else ""
    last_check = "|| (m_last !== ref_m_last)" if has_last else ""
    keep_wire = "" if has_keep else f"    assign m_keep = {m_b}'d0;"
    last_wire = "" if has_last else "    assign m_last = 1'b0;"

    if variant == "skid":
        ref_decl = f"""
    reg ref_mv, ref_ml, ref_sv, ref_sl;
    reg [{m_w - 1}:0] ref_md, ref_sd;
    reg [{m_b - 1}:0] ref_mk, ref_sk;
    wire ref_s_ready = !ref_sv;
    wire ref_m_valid = ref_mv;
    wire [{m_w - 1}:0] ref_m_data = ref_md;
    wire [{m_b - 1}:0] ref_m_keep = ref_mk;
    wire ref_m_last = ref_ml;
"""
        ref_step = """
            if (r_i) begin
                ref_mv = 0; ref_md = 0; ref_mk = 0; ref_ml = 0;
                ref_sv = 0; ref_sd = 0; ref_sk = 0; ref_sl = 0;
            end else begin
                if (!ref_mv || mr_i) begin
                    if (ref_sv) begin
                        ref_mv = 1; ref_md = ref_sd; ref_mk = ref_sk; ref_ml = ref_sl;
                        ref_sv = 0;
                    end else if (sv_i) begin
                        ref_mv = 1; ref_md = sd_i; ref_mk = sk_i; ref_ml = sl_i;
                    end else begin
                        ref_mv = 0;
                    end
                end else if (sv_i && !ref_sv) begin
                    ref_sv = 1; ref_sd = sd_i; ref_sk = sk_i; ref_sl = sl_i;
                end
            end
"""
    elif variant == "upsizer":
        case_lines = []
        for k in range(ratio):
            pos = (ratio - 1 - k) if big_endian else k
            d_lo, d_hi = pos * s_w, (pos + 1) * s_w - 1
            b_lo, b_hi = pos * s_b, (pos + 1) * s_b - 1
            case_lines.append(
                f"                    {k}: begin nd[{d_hi}:{d_lo}] = sd_i; nk[{b_hi}:{b_lo}] = sk_i; end"
            )
        cases_str = "\n".join(case_lines)
        ref_decl = f"""
    reg ref_mv, ref_ml;
    reg [{m_w - 1}:0] ref_md, ref_ad, nd;
    reg [{m_b - 1}:0] ref_mk, ref_ak, nk;
    integer ref_lane;
    wire ref_s_ready = (!ref_mv) || m_ready;
    wire ref_m_valid = ref_mv;
    wire [{m_w - 1}:0] ref_m_data = ref_md;
    wire [{m_b - 1}:0] ref_m_keep = ref_mk;
    wire ref_m_last = ref_ml;
"""
        ref_step = f"""
            if (r_i) begin
                ref_mv = 0; ref_md = 0; ref_mk = 0; ref_ml = 0;
                ref_ad = 0; ref_ak = 0; ref_lane = 0;
            end else begin
                sr_pre = (!ref_mv) || mr_i;
                if (ref_mv && mr_i) ref_mv = 0;
                if (sv_i && sr_pre) begin
                    nd = ref_ad; nk = ref_ak;
                    case (ref_lane)
{cases_str}
                    endcase
                    if (sl_i || (ref_lane == {ratio - 1})) begin
                        ref_mv = 1; ref_md = nd; ref_mk = nk; ref_ml = sl_i;
                        ref_lane = 0; ref_ad = 0; ref_ak = 0;
                    end else begin
                        ref_ad = nd; ref_ak = nk; ref_lane = ref_lane + 1;
                    end
                end
            end
"""
    else:
        case_lines = []
        for k in range(ratio):
            pos = (ratio - 1 - k) if big_endian else k
            d_lo, d_hi = pos * m_w, (pos + 1) * m_w - 1
            b_lo, b_hi = pos * m_b, (pos + 1) * m_b - 1
            case_lines.append(
                f"            {k}: begin ref_m_data = ref_bd[{d_hi}:{d_lo}]; ref_m_keep = ref_bk[{b_hi}:{b_lo}]; end"
            )
        cases_str = "\n".join(case_lines)
        ref_decl = f"""
    reg ref_bv, ref_bl;
    reg [{s_w - 1}:0] ref_bd;
    reg [{s_b - 1}:0] ref_bk;
    integer ref_lane;
    wire ref_s_ready = !ref_bv || (m_ready && (ref_lane == {ratio - 1}));
    wire ref_m_valid = ref_bv;
    reg [{m_w - 1}:0] ref_m_data;
    reg [{m_b - 1}:0] ref_m_keep;
    wire ref_m_last = ref_bv && ref_bl && (ref_lane == {ratio - 1});
    always @(*) begin
        ref_m_data = {m_w}'d0;
        ref_m_keep = {m_b}'d0;
        case (ref_lane)
{cases_str}
            default: begin ref_m_data = {m_w}'d0; ref_m_keep = {m_b}'d0; end
        endcase
    end
"""
        ref_step = f"""
            if (r_i) begin
                ref_bv = 0; ref_bd = 0; ref_bk = 0; ref_bl = 0; ref_lane = 0;
            end else begin
                sr_pre = !ref_bv || (mr_i && (ref_lane == {ratio - 1}));
                if (sv_i && sr_pre) begin
                    ref_bv = 1; ref_bd = sd_i; ref_bk = sk_i; ref_bl = sl_i; ref_lane = 0;
                end else if (ref_bv && mr_i) begin
                    if (ref_lane == {ratio - 1}) begin
                        ref_bv = 0; ref_lane = 0;
                    end else begin
                        ref_lane = ref_lane + 1;
                    end
                end
            end
"""

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                 clk = 1'b0;
    reg                 rst = 1'b1;
    reg                 s_valid = 1'b0;
    wire                s_ready;
    reg  [{s_w - 1}:0] s_data = {s_w}'d0;
    reg  [{s_b - 1}:0] s_keep = {s_b}'d0;
    reg                 s_last = 1'b0;
    wire                m_valid;
    reg                 m_ready = 1'b0;
    wire [{m_w - 1}:0] m_data;
    wire [{m_b - 1}:0] m_keep;
    wire                m_last;
{keep_wire}
{last_wire}

    {module_name} dut (
        .clk(clk), .rst(rst),
        .s_valid(s_valid), .s_ready(s_ready), .s_data(s_data),
{keep_conn}
{last_conn}
        .m_valid(m_valid), .m_ready(m_ready), .m_data(m_data)
    );

    always #5 clk = ~clk;

{ref_decl}
    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [63:0] lfsr = 64'h{(tb_seed & 0xFFFFFFFF) | 1:08x}a55a5aa5;

    function [63:0] next_rng(input [63:0] s);
        begin
            next_rng = {{s[62:0], s[63] ^ s[62] ^ s[60] ^ s[59]}};
        end
    endfunction

    task step_cycle(
        input r_i, input sv_i, input [{s_w - 1}:0] sd_i, input [{s_b - 1}:0] sk_i,
        input sl_i, input mr_i
    );
        reg sr_pre;
        begin
            rst = r_i; s_valid = sv_i; s_data = sd_i; s_keep = sk_i; s_last = sl_i; m_ready = mr_i;
            #1;
            checks = checks + 1;
            if (s_ready !== ref_s_ready) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,sv=%0b,mr=%0b expected=s_ready=%0b got=s_ready=%0b",
                        cycle_idx, r_i, sv_i, mr_i, ref_s_ready, s_ready);
                end
            end
            @(posedge clk);
            #1;
{ref_step}
            #1;
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (m_valid !== ref_m_valid ||
                (ref_m_valid && ((m_data !== ref_m_data) {keep_check} {last_check}))) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,sv=%0b,sd=0x%0h,sk=0x%0h,sl=%0b,mr=%0b expected=mv=%0b,md=0x%0h,mk=0x%0h,ml=%0b got=mv=%0b,md=0x%0h,mk=0x%0h,ml=%0b",
                        cycle_idx, r_i, sv_i, sd_i, sk_i, sl_i, mr_i,
                        ref_m_valid, ref_m_data, ref_m_keep, ref_m_last,
                        m_valid, m_data, m_keep, m_last);
                end
            end
        end
    endtask

    integer i;
    reg [{s_w - 1}:0] rd_v;
    reg [{s_b - 1}:0] rk_v;
    reg sv_b, sl_b, mr_b;
    initial begin
        step_cycle(1'b1, 1'b0, {s_w}'d0, {s_b}'d0, 1'b0, 1'b0);
        step_cycle(1'b1, 1'b1, {s_w}'d1, {s_b}'d1, 1'b1, 1'b1);
        for (i = 0; i < 12; i = i + 1) begin
            lfsr = next_rng(lfsr);
            rd_v = lfsr[{s_w - 1}:0];
            rk_v = lfsr[63:{64 - s_b}] | {s_b}'d1;
            step_cycle(1'b0, 1'b1, rd_v, rk_v, (i == 3 || i == 7 || i == 11), (i != 2 && i != 3 && i != 6));
        end
        lfsr = next_rng(lfsr);
        step_cycle(1'b0, 1'b1, lfsr[{s_w - 1}:0], {s_b}'d1, 1'b0, 1'b0);
        lfsr = next_rng(lfsr);
        step_cycle(1'b0, 1'b1, lfsr[{s_w - 1}:0], {s_b}'d1, 1'b1, 1'b0);
        step_cycle(1'b1, 1'b0, {s_w}'d0, {s_b}'d0, 1'b0, 1'b1);
        for (i = 0; i < 180; i = i + 1) begin
            lfsr = next_rng(lfsr);
            sv_b = (lfsr[1:0] != 2'b00);
            mr_b = (lfsr[3:2] != 2'b00);
            sl_b = (lfsr[6:4] == 3'b111);
            rd_v = lfsr[{s_w - 1}:0];
            rk_v = lfsr[63:{64 - s_b}];
            step_cycle(1'b0, sv_b, rd_v, rk_v, sl_b, mr_b);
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
    grid: list[dict[str, Any]] = []
    # 32 skid buffer configs
    for w in (8, 16, 24, 32, 40, 48, 56, 64):
        for has_keep in (False, True):
            for has_last in (False, True):
                grid.append(
                    {
                        "variant": "skid",
                        "in_w": w,
                        "ratio": 1,
                        "has_keep": has_keep,
                        "has_last": has_last,
                        "big_endian": False,
                    }
                )
    # 16 upsizer + 16 downsizer configs = 32
    width_ratio_pairs = ((8, 2), (16, 2), (24, 2), (32, 2), (8, 3), (16, 3), (8, 4), (16, 4))
    for variant in ("upsizer", "downsizer"):
        for w, r in width_ratio_pairs:
            for big_endian in (False, True):
                grid.append(
                    {
                        "variant": variant,
                        "in_w": w,
                        "ratio": r,
                        "has_keep": True,
                        "has_last": True,
                        "big_endian": big_endian,
                    }
                )
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    variant = rng.choice(["skid", "upsizer", "downsizer"])
    if variant == "skid":
        return {
            "variant": "skid",
            "in_w": rng.choice([8, 16, 24, 32, 40, 48, 56, 64]),
            "ratio": 1,
            "has_keep": rng.choice([False, True]),
            "has_last": rng.choice([False, True]),
            "big_endian": False,
        }
    ratio = rng.choice([2, 3, 4])
    in_w = rng.choice([8, 16, 24, 32]) if ratio == 2 else rng.choice([8, 16])
    return {
        "variant": variant,
        "in_w": in_w,
        "ratio": ratio,
        "has_keep": True,
        "has_last": True,
        "big_endian": rng.choice([False, True]),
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
    variant: str = params["variant"]
    in_w: int = params["in_w"]
    ratio: int = params["ratio"]
    has_keep: bool = params.get("has_keep", True)
    has_last: bool = params.get("has_last", True)
    big_endian: bool = params.get("big_endian", False)

    if variant == "skid":
        s_w, m_w = in_w, in_w
        module_name = f"skid_buf_{in_w}b{'_k' if has_keep else ''}{'_l' if has_last else ''}"
        bug_pool = SKID_BUGS

        def render_fn(bugs: tuple[str, ...]) -> str:
            return _render_skid_rtl(module_name, in_w, has_keep, has_last, bugs)

        title = f"Zero-Bubble Valid/Ready Skid Buffer ({in_w}-bit)"
        sideband = []
        if has_keep:
            sideband.append(f"`{in_w // 8}`-bit `keep`")
        if has_last:
            sideband.append("1-bit `last`")
        sb_desc = (" plus " + " and ".join(sideband)) if sideband else ""
        spec_bullets = [
            "Synchronous active-high reset `rst` clears `m_valid`, output payload registers, and internal skid storage.",
            f"Two-slot zero-bubble skid buffer carrying `{in_w}`-bit data{sb_desc}.",
            "`s_ready` must be driven strictly from registered state (`!skid_valid`) with zero combinational path from `m_ready`.",
            "When `!m_valid || m_ready`: drain skid register into `m_*` if `skid_valid`, else accept `s_*` directly into `m_*` if `s_valid`, else clear `m_valid`.",
            "When `m_valid && !m_ready` (output stalled): if `s_valid && !skid_valid`, capture `s_*` into skid register (`skid_valid <= 1'b1`).",
        ]
    elif variant == "upsizer":
        s_w, m_w = in_w, in_w * ratio
        endian_tag = "be" if big_endian else "le"
        module_name = f"stream_upsizer_{s_w}to{m_w}_{endian_tag}"
        bug_pool = UPSIZER_BUGS

        def render_fn(bugs: tuple[str, ...]) -> str:
            return _render_upsizer_rtl(module_name, in_w, ratio, big_endian, bugs)

        title = f"Valid/Ready Stream Upsizer ({s_w}-bit to {m_w}-bit, 1:{ratio}, {'big' if big_endian else 'little'}-endian)"
        order_desc = (
            f"big-endian (lane 0 in MSBs `[{m_w - 1}:{m_w - s_w}]`, ..., lane {ratio - 1} in LSBs `[{s_w - 1}:0]`)"
            if big_endian
            else f"little-endian (lane 0 in LSBs `[{s_w - 1}:0]`, ..., lane {ratio - 1} in MSBs `[{m_w - 1}:{m_w - s_w}]`)"
        )
        spec_bullets = [
            "Synchronous active-high reset `rst` clears internal lane accumulator, lane index, and registered output (`m_valid`, `m_data`, `m_keep`, `m_last`).",
            "`s_ready = !m_valid || m_ready` (zero-bubble input acceptance).",
            f"Packs up to {ratio} narrow `{s_w}`-bit beats {order_desc}.",
            f"When `s_valid && s_ready` occurs on lane `{ratio - 1}` OR with `s_last == 1`, emit the assembled wide beat into `m_*` with `m_last <= s_last`, unfilled lanes zeroed in both `m_data` and `m_keep`, and reset the accumulator and lane counter to 0.",
            "When `m_valid && m_ready` without a simultaneous beat emission, clear `m_valid <= 1'b0`. Hold `m_*` stable while `m_valid && !m_ready`.",
        ]
    else:
        s_w, m_w = in_w * ratio, in_w
        endian_tag = "be" if big_endian else "le"
        module_name = f"stream_downsizer_{s_w}to{m_w}_{endian_tag}"
        bug_pool = DOWNSIZER_BUGS

        def render_fn(bugs: tuple[str, ...]) -> str:
            return _render_downsizer_rtl(module_name, in_w, ratio, big_endian, bugs)

        title = f"Valid/Ready Stream Downsizer ({s_w}-bit to {m_w}-bit, {ratio}:1, {'big' if big_endian else 'little'}-endian)"
        order_desc = (
            f"big-endian (`lane 0` = MSBs `[{s_w - 1}:{s_w - m_w}]`, ..., `lane {ratio - 1}` = LSBs `[{m_w - 1}:0]`)"
            if big_endian
            else f"little-endian (`lane 0` = LSBs `[{m_w - 1}:0]`, ..., `lane {ratio - 1}` = MSBs `[{s_w - 1}:{s_w - m_w}]`)"
        )
        spec_bullets = [
            "Synchronous active-high reset `rst` clears internal buffer valid/data/keep/last and lane counter.",
            f"Accepts a wide `{s_w}`-bit beat when `s_ready = !buf_valid || (m_ready && lane == {ratio - 1})`.",
            f"Emits {ratio} narrow `{m_w}`-bit beats {order_desc} with `m_valid = buf_valid`.",
            f"`m_last` is asserted ONLY on the final lane (`lane == {ratio - 1}`) when the buffered wide beat had `s_last == 1`.",
            f"On `buf_valid && m_ready` without a simultaneous new input capture: advance `lane` if `lane < {ratio - 1}`, else clear `buf_valid <= 1'b0` and `lane <= 0`.",
        ]

    ports = _ports(variant, s_w, m_w, has_keep=has_keep, has_last=has_last)
    gold_rtl = render_fn(())
    bug_tags: tuple[str, ...] = ()
    if mode == "design_from_spec":
        starter_code = build_stub_rtl(module_name, ports)
    else:
        n_bugs = 2 if (difficulty == "hard" and len(bug_pool) >= 2) else 1
        bug_tags = tuple(sorted(rng.sample(list(bug_pool), n_bugs)))
        starter_code = render_fn(bug_tags)

    tb_seed = rng.randint(1, 0x7FFFFFFE)
    testbench_sv = _render_tb(module_name, params, tb_seed)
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
