"""Family 4: Parameterized Parallel CRC Generator & Checker."""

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

FAMILY_NAME = "crc_engine"

POLYS_BY_WIDTH: dict[int, tuple[tuple[str, int], ...]] = {
    8: (
        ("CRC8_SMBUS", 0x07),
        ("CRC8_MAXIM", 0x31),
        ("CRC8_CDMA2000", 0x9B),
        ("CRC8_DVB_S2", 0xD5),
        ("CRC8_SAE_J1850", 0x1D),
        ("CRC8_AUTOSAR", 0x2F),
    ),
    16: (
        ("CRC16_CCITT", 0x1021),
        ("CRC16_IBM", 0x8005),
        ("CRC16_DNP", 0x3D65),
        ("CRC16_CDMA2000", 0xC867),
        ("CRC16_TELEDISK", 0xA097),
    ),
    32: (
        ("CRC32_IEEE", 0x04C11DB7),
        ("CRC32C_CASTAGNOLI", 0x1EDC6F41),
        ("CRC32D", 0xA833982B),
        ("CRC32Q", 0x814141AB),
    ),
}

BUG_TYPES = (
    "wrong_init",
    "missing_xor_out",
    "wrong_bit_order",
    "missing_clear_with_valid",
    "corrupted_poly_lsb",
)


def _ports(crc_w: int, data_w: int, check_mode: bool) -> list[Port]:
    ports = [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("clear", "input", 1),
        Port("data_valid", "input", 1),
        Port("data_in", "input", data_w),
    ]
    if check_mode:
        ports.append(Port("expected_crc", "input", crc_w))
    ports.append(Port("crc_out", "output", crc_w, is_reg=False))
    if check_mode:
        ports.append(Port("crc_match", "output", 1, is_reg=False))
    return ports


def _bit_reverse_concat(sig: str, width: int) -> str:
    bits = ", ".join(f"{sig}[{i}]" for i in range(width))
    return "{" + bits + "}"


def _render_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    crc_w: int = params["crc_w"]
    data_w: int = params["data_w"]
    poly: int = params["poly"]
    init_val: int = params["init_val"]
    xor_out: int = params["xor_out"]
    reflect_in: bool = params["reflect_in"]
    reflect_out: bool = params["reflect_out"]
    check_mode: bool = params["check_mode"]

    mask = (1 << crc_w) - 1
    eff_init = (init_val ^ mask) if ("wrong_init" in bug_tags) else init_val
    eff_xor = (xor_out ^ mask) if ("missing_xor_out" in bug_tags) else xor_out
    eff_ref_in = (not reflect_in) if ("wrong_bit_order" in bug_tags) else reflect_in
    eff_poly = (poly ^ 1) if ("corrupted_poly_lsb" in bug_tags) else poly
    clear_bug = "missing_clear_with_valid" in bug_tags

    ports = _ports(crc_w, data_w, check_mode)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    lines = header + [
        f"    reg [{crc_w - 1}:0] crc_reg;",
        f"    wire [{crc_w - 1}:0] init_const = {crc_w}'h{eff_init:x};",
        f"    wire [{crc_w - 1}:0] base_crc = {'crc_reg' if clear_bug else '(clear ? init_const : crc_reg)'};",
        f"    reg [{crc_w - 1}:0] next_crc;",
        "    reg fb;",
        "",
        "    always @(*) begin",
        "        next_crc = base_crc;",
        "        fb = 1'b0;",
    ]
    for step in range(data_w):
        bit_idx = step if eff_ref_in else (data_w - 1 - step)
        lines.append(f"        fb = next_crc[{crc_w - 1}] ^ data_in[{bit_idx}];")
        lines.append(
            f"        next_crc = {{next_crc[{crc_w - 2}:0], 1'b0}} ^ (fb ? {crc_w}'h{eff_poly:x} : {crc_w}'d0);"
        )
    lines += [
        "    end",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            crc_reg <= init_const;",
        "        end else if (data_valid) begin",
        "            crc_reg <= next_crc;",
        "        end else if (clear) begin",
        "            crc_reg <= init_const;",
        "        end",
        "    end",
        "",
    ]
    ref_expr = _bit_reverse_concat("crc_reg", crc_w) if reflect_out else "crc_reg"
    lines.append(f"    wire [{crc_w - 1}:0] crc_final = {ref_expr};")
    lines.append(f"    assign crc_out = crc_final ^ {crc_w}'h{eff_xor:x};")
    if check_mode:
        lines.append("    assign crc_match = (crc_out == expected_crc);")
    lines += ["endmodule", ""]
    return "\n".join(lines)


def _render_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    crc_w: int = params["crc_w"]
    data_w: int = params["data_w"]
    poly: int = params["poly"]
    init_val: int = params["init_val"]
    xor_out: int = params["xor_out"]
    reflect_in: bool = params["reflect_in"]
    reflect_out: bool = params["reflect_out"]
    check_mode: bool = params["check_mode"]

    ref_in_int = 1 if reflect_in else 0
    ref_out_int = 1 if reflect_out else 0
    chk_int = 1 if check_mode else 0

    extra_decls = (
        f"    reg  [{crc_w - 1}:0] expected_crc = {crc_w}'d0;\n    wire                crc_match;"
        if check_mode
        else ""
    )
    extra_conn = "        .expected_crc(expected_crc), .crc_match(crc_match)," if check_mode else ""
    set_exp_port = "            expected_crc = ec_i;" if check_mode else ""
    match_check = "|| (crc_match !== (exp_out == ec_i))" if check_mode else ""
    match_fmt_exp = ",match=%0b" if check_mode else ""
    match_arg_exp = ", (exp_out == ec_i)" if check_mode else ""
    match_arg_got = ", crc_match" if check_mode else ""

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                 clk = 1'b0;
    reg                 rst = 1'b1;
    reg                 clear = 1'b0;
    reg                 data_valid = 1'b0;
    reg  [{data_w - 1}:0] data_in = {data_w}'d0;
    wire [{crc_w - 1}:0] crc_out;
{extra_decls}

    {module_name} dut (
        .clk(clk), .rst(rst), .clear(clear), .data_valid(data_valid), .data_in(data_in),
{extra_conn}
        .crc_out(crc_out)
    );

    always #5 clk = ~clk;

    reg [{crc_w - 1}:0] ref_reg = {crc_w}'h{init_val:x};
    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    function [{crc_w - 1}:0] crc_step(input [{crc_w - 1}:0] cur, input [{data_w - 1}:0] din);
        integer k;
        reg [{crc_w - 1}:0] c;
        reg bit_in, fb;
        begin
            c = cur;
            for (k = 0; k < {data_w}; k = k + 1) begin
                bit_in = ({ref_in_int} != 0) ? din[k] : din[{data_w - 1} - k];
                fb = c[{crc_w - 1}] ^ bit_in;
                c = {{c[{crc_w - 2}:0], 1'b0}} ^ (fb ? {crc_w}'h{poly:x} : {crc_w}'d0);
            end
            crc_step = c;
        end
    endfunction

    function [{crc_w - 1}:0] finalize_crc(input [{crc_w - 1}:0] cur);
        integer k;
        reg [{crc_w - 1}:0] r;
        begin
            if ({ref_out_int} != 0) begin
                for (k = 0; k < {crc_w}; k = k + 1) r[k] = cur[{crc_w - 1} - k];
            end else begin
                r = cur;
            end
            finalize_crc = r ^ {crc_w}'h{xor_out:x};
        end
    endfunction

    task step_cycle(input r_i, input cl_i, input dv_i, input [{data_w - 1}:0] di_i, input [{crc_w - 1}:0] ec_i);
        reg [{crc_w - 1}:0] base_c, exp_out;
        begin
            rst = r_i; clear = cl_i; data_valid = dv_i; data_in = di_i;
{set_exp_port}
            @(posedge clk);
            #1;
            if (r_i) begin
                ref_reg = {crc_w}'h{init_val:x};
            end else if (dv_i) begin
                base_c = cl_i ? {crc_w}'h{init_val:x} : ref_reg;
                ref_reg = crc_step(base_c, di_i);
            end else if (cl_i) begin
                ref_reg = {crc_w}'h{init_val:x};
            end
            exp_out = finalize_crc(ref_reg);
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (crc_out !== exp_out {match_check}) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,clr=%0b,dv=%0b,din=0x%0h expected=crc=0x%0h{match_fmt_exp} got=crc=0x%0h{match_fmt_exp}",
                        cycle_idx, r_i, cl_i, dv_i, di_i, exp_out{match_arg_exp}, crc_out{match_arg_got});
                end
            end
        end
    endtask

    integer i;
    reg [{data_w - 1}:0] din_v;
    reg [{crc_w - 1}:0] ec_v;
    reg cl_b, dv_b;
    initial begin
        // Reset check
        step_cycle(1'b1, 1'b0, 1'b0, {data_w}'d0, finalize_crc({crc_w}'h{init_val:x}));
        // Directed message words + simultaneous clear & data_valid
        step_cycle(1'b0, 1'b0, 1'b1, {data_w}'h31, {crc_w}'d0);
        step_cycle(1'b0, 1'b0, 1'b1, {data_w}'h32, {crc_w}'d0);
        step_cycle(1'b0, 1'b1, 1'b1, {data_w}'h33, {crc_w}'d0);
        step_cycle(1'b0, 1'b0, 1'b0, {data_w}'h55, finalize_crc(ref_reg));
        step_cycle(1'b0, 1'b1, 1'b0, {data_w}'h00, finalize_crc({crc_w}'h{init_val:x}));
        // Randomized stress
        for (i = 0; i < 150; i = i + 1) begin
            lfsr = next_rng(lfsr);
            cl_b = (lfsr[3:0] == 4'hF);
            dv_b = (lfsr[5:4] != 2'b00);
            din_v = lfsr[{data_w - 1}:0];
            ec_v = (lfsr[6] && {chk_int} != 0) ? finalize_crc(dv_b ? crc_step(cl_b ? {crc_w}'h{init_val:x} : ref_reg, din_v) : (cl_b ? {crc_w}'h{init_val:x} : ref_reg)) : lfsr[{crc_w - 1}:0];
            step_cycle(1'b0, cl_b, dv_b, din_v, ec_v);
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
    for crc_w in (8, 16, 32):
        mask = (1 << crc_w) - 1
        for poly_name, poly in POLYS_BY_WIDTH[crc_w]:
            for data_w in (8, 16):
                if data_w > crc_w:
                    continue
                for init_all_ones in (False, True):
                    for xor_all_ones in (False, True):
                        for reflect in (False, True):
                            for check_mode in (False, True):
                                grid.append(
                                    {
                                        "crc_w": crc_w,
                                        "data_w": data_w,
                                        "poly_name": poly_name,
                                        "poly": poly,
                                        "init_val": mask if init_all_ones else 0,
                                        "xor_out": mask if xor_all_ones else 0,
                                        "reflect_in": reflect,
                                        "reflect_out": reflect,
                                        "check_mode": check_mode,
                                    }
                                )
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    crc_w = rng.choice([8, 16, 32])
    mask = (1 << crc_w) - 1
    poly_name, poly = rng.choice(POLYS_BY_WIDTH[crc_w])
    data_w = 8 if crc_w == 8 else rng.choice([8, 16])
    return {
        "crc_w": crc_w,
        "data_w": data_w,
        "poly_name": poly_name,
        "poly": poly,
        "init_val": rng.choice([0, mask]),
        "xor_out": rng.choice([0, mask]),
        "reflect_in": rng.choice([False, True]),
        "reflect_out": rng.choice([False, True]),
        "check_mode": rng.choice([False, True]),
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
    crc_w: int = params["crc_w"]
    data_w: int = params["data_w"]
    poly_name: str = params["poly_name"]
    poly: int = params["poly"]
    init_val: int = params["init_val"]
    xor_out: int = params["xor_out"]
    reflect_in: bool = params["reflect_in"]
    reflect_out: bool = params["reflect_out"]
    check_mode: bool = params["check_mode"]

    module_name = (
        f"crc{crc_w}_d{data_w}_{poly_name.lower()}_r{int(reflect_in)}{int(reflect_out)}"
        f"_i{init_val & 0xFF:02x}_x{xor_out & 0xFF:02x}{'_chk' if check_mode else ''}"
    )
    ports = _ports(crc_w, data_w, check_mode)
    gold_rtl = _render_rtl(module_name, params)

    bug_tags: tuple[str, ...] = ()
    if mode == "design_from_spec":
        starter_code = build_stub_rtl(module_name, ports)
    else:
        n_bugs = 2 if difficulty == "hard" else 1
        bug_tags = tuple(sorted(rng.sample(list(BUG_TYPES), n_bugs)))
        starter_code = _render_rtl(module_name, params, bug_tags=bug_tags)

    tb_seed = rng.randint(1, 0x7FFFFFFE)
    testbench_sv = _render_tb(module_name, params, tb_seed)
    bit_order_desc = (
        f"LSB-first (`reflect_in = true`: process `data_in[0]` through `data_in[{data_w - 1}]`)"
        if reflect_in
        else f"MSB-first (`reflect_in = false`: process `data_in[{data_w - 1}]` down to `data_in[0]`)"
    )
    out_ref_desc = (
        f"Bit-reverse internal `crc_reg` before XORing with `XOR_OUT = {crc_w}'h{xor_out:x}` (`reflect_out = true`)."
        if reflect_out
        else f"Do not bit-reverse `crc_reg`; `crc_out = crc_reg ^ {crc_w}'h{xor_out:x}` (`reflect_out = false`)."
    )
    spec_bullets = [
        f"Single-cycle parallel {crc_w}-bit CRC engine over {data_w}-bit input words using polynomial `{crc_w}'h{poly:x}` ({poly_name}).",
        f"Synchronous active-high reset `rst` initializes internal `crc_reg` to `INIT_VAL = {crc_w}'h{init_val:x}`.",
        f"Parallel update processes {data_w} bits in one cycle, {bit_order_desc}. For each input bit `b`: `fb = c[{crc_w - 1}] ^ b; c = {{c[{crc_w - 2}:0], 1'b0}} ^ (fb ? {crc_w}'h{poly:x} : 0)`.",
        "`clear` semantics on `posedge clk`: if `clear && data_valid`, start from `INIT_VAL` and absorb `data_in` in that same cycle; if `clear && !data_valid`, reset `crc_reg <= INIT_VAL`; if `!clear && data_valid`, absorb `data_in` into `crc_reg`; else hold `crc_reg`.",
        out_ref_desc,
    ]
    if check_mode:
        spec_bullets.append("Checker output: `crc_match = (crc_out == expected_crc)`.")

    prompt = build_prompt(
        title=f"Parallel CRC-{crc_w} Engine ({poly_name}, {data_w}-bit data)",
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
