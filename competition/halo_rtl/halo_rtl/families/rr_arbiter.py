"""Family 3: Parameterized N-Way Round-Robin / Masked Priority Arbiter."""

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

FAMILY_NAME = "rr_arbiter"

BASE_BUGS = (
    "fixed_priority_only",
    "ptr_no_advance",
    "multi_hot_gnt",
    "inferred_latch_idx",
)


def _ports(n_req: int, idx_w: int, registered_grant: bool, lock_mode: bool, mask_en: bool) -> list[Port]:
    ports = [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("req", "input", n_req),
    ]
    if mask_en:
        ports.append(Port("mask", "input", n_req))
    if lock_mode:
        ports.append(Port("lock", "input", 1))
    ports += [
        Port("gnt", "output", n_req, is_reg=registered_grant),
        Port("gnt_valid", "output", 1, is_reg=registered_grant),
        Port("gnt_idx", "output", idx_w, is_reg=registered_grant),
    ]
    return ports


def _render_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    n_req: int = params["n_req"]
    registered_grant: bool = params["registered_grant"]
    lock_mode: bool = params["lock_mode"]
    mask_en: bool = params["mask_en"]
    idx_w = (n_req - 1).bit_length()

    ports = _ports(n_req, idx_w, registered_grant, lock_mode, mask_en)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    fixed_prio = "fixed_priority_only" in bug_tags
    ptr_no_adv = "ptr_no_advance" in bug_tags
    multi_hot = "multi_hot_gnt" in bug_tags
    latch_idx = "inferred_latch_idx" in bug_tags
    lock_ignored = "lock_ignored" in bug_tags

    eff_expr = "(req & mask)" if mask_en else "req"
    lines = header + [
        f"    reg [{idx_w - 1}:0] ptr;",
    ]
    if lock_mode:
        lines.append(f"    reg [{n_req - 1}:0] prev_gnt;")
    lines += [
        f"    wire [{n_req - 1}:0] eff_req = {eff_expr};",
        f"    wire [{n_req - 1}:0] mask_ge = ({{{n_req}{{1'b1}}}} << ptr);",
        f"    wire [{n_req - 1}:0] masked_req = eff_req & mask_ge;",
    ]
    if multi_hot:
        lines += [
            f"    wire [{n_req - 1}:0] masked_gnt = masked_req;",
            f"    wire [{n_req - 1}:0] raw_gnt    = eff_req;",
        ]
    else:
        one_lit = f"{{{{{n_req - 1}{{1'b0}}}}, 1'b1}}"
        lines += [
            f"    wire [{n_req - 1}:0] masked_gnt = masked_req & (~masked_req + {one_lit});",
            f"    wire [{n_req - 1}:0] raw_gnt    = eff_req & (~eff_req + {one_lit});",
        ]

    lines.append(f"    wire [{n_req - 1}:0] rr_gnt = (|masked_req) ? masked_gnt : raw_gnt;")
    if lock_mode:
        hold_expr = "1'b0" if lock_ignored else "lock && (|(eff_req & prev_gnt))"
        lines += [
            f"    wire hold_grant = {hold_expr};",
            f"    wire [{n_req - 1}:0] comb_gnt = hold_grant ? prev_gnt : rr_gnt;",
        ]
    else:
        lines.append(f"    wire [{n_req - 1}:0] comb_gnt = rr_gnt;")

    lines += [
        "    wire comb_valid = |comb_gnt;",
        f"    reg [{idx_w - 1}:0] comb_idx;",
        "    always @(*) begin",
    ]
    if not latch_idx:
        lines.append(f"        comb_idx = {idx_w}'d0;")
    lines.append("        case (comb_gnt)")
    for i in range(n_req):
        oh = 1 << i
        lines.append(f"            {n_req}'h{oh:x}: comb_idx = {idx_w}'d{i};")
    if not latch_idx:
        lines.append(f"            default: comb_idx = {idx_w}'d0;")
    lines += [
        "        endcase",
        "    end",
        "",
        f"    wire [{idx_w - 1}:0] next_ptr = (comb_idx == {idx_w}'d{n_req - 1}) ? {idx_w}'d0 : (comb_idx + {idx_w}'d1);",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        f"            ptr <= {idx_w}'d0;",
    ]
    if lock_mode:
        lines.append(f"            prev_gnt <= {n_req}'d0;")
    if registered_grant:
        lines += [
            f"            gnt       <= {n_req}'d0;",
            "            gnt_valid <= 1'b0;",
            f"            gnt_idx   <= {idx_w}'d0;",
        ]
    lines.append("        end else begin")
    if lock_mode:
        lines.append("            prev_gnt <= comb_gnt;")
    if not fixed_prio:
        upd_cond = "comb_valid && !hold_grant" if lock_mode else "comb_valid"
        ptr_rhs = "comb_idx" if ptr_no_adv else "next_ptr"
        lines += [
            f"            if ({upd_cond}) begin",
            f"                ptr <= {ptr_rhs};",
            "            end",
        ]
    if registered_grant:
        lines += [
            "            gnt       <= comb_gnt;",
            "            gnt_valid <= comb_valid;",
            "            gnt_idx   <= comb_idx;",
        ]
    lines += [
        "        end",
        "    end",
    ]
    if not registered_grant:
        lines += [
            "    assign gnt       = comb_gnt;",
            "    assign gnt_valid = comb_valid;",
            "    assign gnt_idx   = comb_idx;",
        ]
    lines += ["endmodule", ""]
    return "\n".join(lines)


def _render_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    n_req: int = params["n_req"]
    registered_grant: bool = params["registered_grant"]
    lock_mode: bool = params["lock_mode"]
    mask_en: bool = params["mask_en"]
    idx_w = (n_req - 1).bit_length()

    port_decls = [
        "    reg                 clk = 1'b0;",
        "    reg                 rst = 1'b1;",
        f"    reg  [{n_req - 1}:0] req = {n_req}'d0;",
    ]
    port_conns = ["        .clk(clk), .rst(rst), .req(req),"]
    if mask_en:
        port_decls.append(f"    reg  [{n_req - 1}:0] mask = {{{n_req}{{1'b1}}}};")
        port_conns.append("        .mask(mask),")
    if lock_mode:
        port_decls.append("    reg                 lock = 1'b0;")
        port_conns.append("        .lock(lock),")
    port_decls += [
        f"    wire [{n_req - 1}:0] gnt;",
        "    wire                gnt_valid;",
        f"    wire [{idx_w - 1}:0] gnt_idx;",
    ]
    port_conns.append("        .gnt(gnt), .gnt_valid(gnt_valid), .gnt_idx(gnt_idx)")

    set_mask = "            mask = m_i;" if mask_en else ""
    set_lock = "            lock = l_i;" if lock_mode else ""
    eff_ref = "r_i & m_i" if mask_en else "r_i"
    reg_int = 1 if registered_grant else 0
    lock_int = 1 if lock_mode else 0

    return f"""`timescale 1ns/1ps
module tb_{module_name};
{chr(10).join(port_decls)}

    {module_name} dut (
{chr(10).join(port_conns)}
    );

    always #5 clk = ~clk;

    integer ref_ptr = 0;
    reg [{n_req - 1}:0] ref_prev_gnt = {n_req}'d0;
    reg [{n_req - 1}:0] exp_gnt_reg = {n_req}'d0;
    reg                 exp_val_reg = 1'b0;
    reg [{idx_w - 1}:0] exp_idx_reg = {idx_w}'d0;

    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task step_cycle(input rst_i, input [{n_req - 1}:0] r_i, input [{n_req - 1}:0] m_i, input l_i);
        reg [{n_req - 1}:0] eff;
        reg [{n_req - 1}:0] cg;
        reg cv;
        reg [{idx_w - 1}:0] ci;
        reg hold;
        integer k, cand, found;
        reg [{n_req - 1}:0] eg;
        reg ev;
        reg [{idx_w - 1}:0] ei;
        begin
            rst = rst_i;
            req = r_i;
{set_mask}
{set_lock}
            eff = {eff_ref};
            hold = ({lock_int} != 0) && l_i && (|(eff & ref_prev_gnt));
            cg = {n_req}'d0;
            cv = 1'b0;
            ci = {idx_w}'d0;
            if (hold) begin
                cg = ref_prev_gnt;
                cv = |cg;
                for (k = 0; k < {n_req}; k = k + 1) begin
                    if (cg[k]) ci = k[{idx_w - 1}:0];
                end
            end else begin
                found = 0;
                for (k = 0; k < {n_req}; k = k + 1) begin
                    cand = (ref_ptr + k) % {n_req};
                    if (!found && eff[cand]) begin
                        cg[cand] = 1'b1;
                        cv = 1'b1;
                        ci = cand[{idx_w - 1}:0];
                        found = 1;
                    end
                end
            end

            if ({reg_int} == 0 && !rst_i) begin
                #1;
                checks = checks + 1;
                if (gnt !== cg || gnt_valid !== cv || gnt_idx !== ci) begin
                    mismatches = mismatches + 1;
                    if (mismatches <= 8) begin
                        $display("MISMATCH cycle=%0d inputs=rst=%0b,req=0x%0h,mask=0x%0h,lock=%0b expected=gnt=0x%0h,val=%0b,idx=%0d got=gnt=0x%0h,val=%0b,idx=%0d",
                            cycle_idx, rst_i, r_i, m_i, l_i, cg, cv, ci, gnt, gnt_valid, gnt_idx);
                    end
                end
            end

            @(posedge clk);
            #1;
            if (rst_i) begin
                ref_ptr = 0;
                ref_prev_gnt = {n_req}'d0;
                exp_gnt_reg = {n_req}'d0;
                exp_val_reg = 1'b0;
                exp_idx_reg = {idx_w}'d0;
            end else begin
                ref_prev_gnt = cg;
                if (cv && !hold) begin
                    ref_ptr = (ci + 1) % {n_req};
                end
                exp_gnt_reg = cg;
                exp_val_reg = cv;
                exp_idx_reg = ci;
            end
            cycle_idx = cycle_idx + 1;
            if ({reg_int} != 0) begin
                checks = checks + 1;
                eg = exp_gnt_reg; ev = exp_val_reg; ei = exp_idx_reg;
                if (gnt !== eg || gnt_valid !== ev || gnt_idx !== ei) begin
                    mismatches = mismatches + 1;
                    if (mismatches <= 8) begin
                        $display("MISMATCH cycle=%0d inputs=rst=%0b,req=0x%0h,mask=0x%0h,lock=%0b expected=gnt=0x%0h,val=%0b,idx=%0d got=gnt=0x%0h,val=%0b,idx=%0d",
                            cycle_idx, rst_i, r_i, m_i, l_i, eg, ev, ei, gnt, gnt_valid, gnt_idx);
                    end
                end
            end
        end
    endtask

    integer i;
    reg [{n_req - 1}:0] rr, mm;
    reg ll;
    initial begin
        step_cycle(1'b1, {n_req}'d0, {{{n_req}{{1'b1}}}}, 1'b0);
        step_cycle(1'b1, {{{n_req}{{1'b1}}}}, {{{n_req}{{1'b1}}}}, 1'b1);
        // Full rotation with all requesters active
        for (i = 0; i < {n_req * 2}; i = i + 1) begin
            step_cycle(1'b0, {{{n_req}{{1'b1}}}}, {{{n_req}{{1'b1}}}}, 1'b0);
        end
        // Lock hold test (holds current requester for 3 cycles then releases)
        step_cycle(1'b0, {{{n_req}{{1'b1}}}}, {{{n_req}{{1'b1}}}}, 1'b1);
        step_cycle(1'b0, {{{n_req}{{1'b1}}}}, {{{n_req}{{1'b1}}}}, 1'b1);
        step_cycle(1'b0, {{{n_req}{{1'b1}}}}, {{{n_req}{{1'b1}}}}, 1'b0);
        // Zero requests test
        step_cycle(1'b0, {n_req}'d0, {{{n_req}{{1'b1}}}}, 1'b0);
        // Randomized stress
        for (i = 0; i < 160; i = i + 1) begin
            lfsr = next_rng(lfsr);
            rr = lfsr[{n_req - 1}:0];
            mm = lfsr[31:{32 - n_req}];
            ll = (lfsr[20:19] == 2'b11);
            step_cycle(1'b0, rr, mm, ll);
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
    for n_req in (4, 5, 6, 7, 8, 9, 10, 12, 14, 16):
        for registered_grant in (False, True):
            for lock_mode in (False, True):
                for mask_en in (False, True):
                    grid.append(
                        {
                            "n_req": n_req,
                            "registered_grant": registered_grant,
                            "lock_mode": lock_mode,
                            "mask_en": mask_en,
                        }
                    )
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    return {
        "n_req": rng.choice([4, 5, 6, 7, 8, 9, 10, 12, 14, 16]),
        "registered_grant": rng.choice([False, True]),
        "lock_mode": rng.choice([False, True]),
        "mask_en": rng.choice([False, True]),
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
    n_req: int = params["n_req"]
    registered_grant: bool = params["registered_grant"]
    lock_mode: bool = params["lock_mode"]
    mask_en: bool = params["mask_en"]
    idx_w = (n_req - 1).bit_length()

    module_name = (
        f"rr_arb_{n_req}w_{'reg' if registered_grant else 'comb'}"
        f"{'_lock' if lock_mode else ''}{'_mask' if mask_en else ''}"
    )
    ports = _ports(n_req, idx_w, registered_grant, lock_mode, mask_en)
    gold_rtl = _render_rtl(module_name, params)

    bug_tags: tuple[str, ...] = ()
    if mode == "design_from_spec":
        starter_code = build_stub_rtl(module_name, ports)
    else:
        pool = list(BASE_BUGS) + (["lock_ignored"] if lock_mode else [])
        n_bugs = 2 if difficulty == "hard" else 1
        # Avoid pairing fixed_priority_only + ptr_no_advance (both edit ptr update)
        first = rng.choice(pool)
        chosen = [first]
        if n_bugs == 2:
            pool2 = [
                b
                for b in pool
                if b != first and not ({first, b} == {"fixed_priority_only", "ptr_no_advance"})
            ]
            chosen.append(rng.choice(pool2))
        bug_tags = tuple(sorted(chosen))
        starter_code = _render_rtl(module_name, params, bug_tags=bug_tags)

    tb_seed = rng.randint(1, 0x7FFFFFFE)
    testbench_sv = _render_tb(module_name, params, tb_seed)
    spec_bullets = [
        f"{n_req}-way round-robin arbiter with synchronous active-high reset `rst` initializing priority pointer `ptr` to 0.",
        ("Effective requests are `eff_req = req & mask`." if mask_en else "Effective requests are `eff_req = req`."),
        f"Starting cyclically from `ptr`, select the first asserted bit in `eff_req` (`ptr, (ptr+1)%{n_req}, ...`). Output `gnt` MUST be strictly one-hot (or all zeros when no effective request is active), `gnt_valid = |gnt`, and `gnt_idx` is the {idx_w}-bit binary index of the granted bit (0 when no grant).",
        (
            "Lock/hold mode: track the previous cycle's granted one-hot vector `prev_gnt` (reset to 0). When `lock && |(eff_req & prev_gnt)`, keep granting `prev_gnt` and do NOT advance `ptr`."
            if lock_mode
            else "No lock mode."
        ),
        f"On `posedge clk`, whenever a grant occurs"
        + (" and is not held by `lock`" if lock_mode else "")
        + f", update `ptr <= (gnt_idx == {n_req - 1}) ? 0 : gnt_idx + 1`. When idle (`!gnt_valid`), `ptr` holds its value.",
        (
            "Outputs `gnt`, `gnt_valid`, `gnt_idx` are 1-cycle registered on `posedge clk` (cleared to 0 on `rst`)."
            if registered_grant
            else "Outputs `gnt`, `gnt_valid`, `gnt_idx` are combinational from current inputs and `ptr`."
        ),
    ]
    prompt = build_prompt(
        title=f"{n_req}-Way Round-Robin Arbiter ({'Registered' if registered_grant else 'Combinational'})",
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
