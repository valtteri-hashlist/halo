"""Family 5: Parameterized Protocol FSMs (SPI Master & UART TX/RX Controller)."""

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

FAMILY_NAME = "protocol_fsm"

SPI_BUGS = ("spi_wrong_cpha", "spi_wrong_idle_sclk", "spi_off_by_one_bits", "spi_wrong_bit_order")
UART_BUGS = ("uart_baud_off_by_one", "uart_wrong_parity_or_stop", "uart_msb_first_tx")


def _spi_ports(data_w: int) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("tx_valid", "input", 1),
        Port("tx_ready", "output", 1, is_reg=False),
        Port("tx_data", "input", data_w),
        Port("rx_valid", "output", 1, is_reg=True),
        Port("rx_data", "output", data_w, is_reg=True),
        Port("busy", "output", 1, is_reg=False),
        Port("sclk", "output", 1, is_reg=True),
        Port("cs_n", "output", 1, is_reg=True),
        Port("mosi", "output", 1, is_reg=True),
        Port("miso", "input", 1),
    ]


def _uart_ports(data_w: int) -> list[Port]:
    return [
        Port("clk", "input", 1),
        Port("rst", "input", 1),
        Port("tx_valid", "input", 1),
        Port("tx_ready", "output", 1, is_reg=False),
        Port("tx_data", "input", data_w),
        Port("tx_serial", "output", 1, is_reg=True),
        Port("rx_serial", "input", 1),
        Port("rx_valid", "output", 1, is_reg=True),
        Port("rx_data", "output", data_w, is_reg=True),
        Port("rx_parity_err", "output", 1, is_reg=True),
        Port("rx_frame_err", "output", 1, is_reg=True),
    ]


def _render_spi_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    data_w: int = params["data_w"]
    cpol: int = params["cpol"]
    cpha: int = params["cpha"]
    clk_div: int = params["clk_div"]
    lsb_first: bool = params["lsb_first"]

    eff_cpol = (1 - cpol) if ("spi_wrong_idle_sclk" in bug_tags) else cpol
    eff_cpha = (1 - cpha) if ("spi_wrong_cpha" in bug_tags) else cpha
    eff_lsb = (not lsb_first) if ("spi_wrong_bit_order" in bug_tags) else lsb_first
    total_halves = (2 * (data_w - 1)) if ("spi_off_by_one_bits" in bug_tags) else (2 * data_w)

    div_w = max(1, (clk_div - 1).bit_length())
    hc_w = max(1, (2 * data_w).bit_length())
    ports = _spi_ports(data_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    if eff_cpha == 1:
        rx_reg_w = data_w - 1
        rx_shift_expr = f"{{miso, rx_shift}}" if eff_lsb else f"{{rx_shift, miso}}"
        rx_next_store = f"sampled_rx[{data_w - 1}:1]" if eff_lsb else f"sampled_rx[{data_w - 2}:0]"
    else:
        rx_reg_w = data_w
        rx_shift_expr = (
            f"{{miso, rx_shift[{data_w - 1}:1]}}" if eff_lsb else f"{{rx_shift[{data_w - 2}:0], miso}}"
        )
        rx_next_store = "sampled_rx"
    tx_first_bit = "tx_data[0]" if eff_lsb else f"tx_data[{data_w - 1}]"
    tx_shift_first = (
        f"{{1'b0, tx_data[{data_w - 1}:1]}}" if eff_lsb else f"{{tx_data[{data_w - 2}:0], 1'b0}}"
    )
    tx_cur_bit = "tx_shift[0]" if eff_lsb else f"tx_shift[{data_w - 1}]"
    tx_next_shift = (
        f"{{1'b0, tx_shift[{data_w - 1}:1]}}" if eff_lsb else f"{{tx_shift[{data_w - 2}:0], 1'b0}}"
    )

    lines = header + [
        "    reg                 active;",
        f"    reg  [{div_w - 1}:0] div_cnt;",
        f"    reg  [{hc_w - 1}:0] half_cnt;",
        f"    reg  [{data_w - 1}:0] tx_shift;",
        f"    reg  [{rx_reg_w - 1}:0] rx_shift;",
        "",
        "    assign busy     = active;",
        "    assign tx_ready = !active;",
        "",
        f"    wire [{data_w - 1}:0] sampled_rx = {rx_shift_expr};",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            active   <= 1'b0;",
        f"            div_cnt  <= {div_w}'d0;",
        f"            half_cnt <= {hc_w}'d0;",
        f"            tx_shift <= {data_w}'d0;",
        f"            rx_shift <= {rx_reg_w}'d0;",
        "            rx_valid <= 1'b0;",
        f"            rx_data  <= {data_w}'d0;",
        f"            sclk     <= 1'b{eff_cpol};",
        "            cs_n     <= 1'b1;",
        "            mosi     <= 1'b0;",
        "        end else begin",
        "            rx_valid <= 1'b0;",
        "            if (!active) begin",
        f"                sclk <= 1'b{eff_cpol};",
        "                cs_n <= 1'b1;",
        "                if (tx_valid) begin",
        "                    active   <= 1'b1;",
        "                    cs_n     <= 1'b0;",
        f"                    div_cnt  <= {div_w}'d0;",
        f"                    half_cnt <= {hc_w}'d0;",
        f"                    rx_shift <= {rx_reg_w}'d0;",
    ]
    if eff_cpha == 0:
        lines += [
            f"                    mosi     <= {tx_first_bit};",
            f"                    tx_shift <= {tx_shift_first};",
        ]
    else:
        lines += [
            "                    mosi     <= 1'b0;",
            "                    tx_shift <= tx_data;",
        ]
    lines += [
        "                end",
        "            end else begin",
        f"                if (div_cnt == {div_w}'d{clk_div - 1}) begin",
        f"                    div_cnt <= {div_w}'d0;",
        "                    if (!half_cnt[0]) begin",
        f"                        sclk     <= 1'b{1 - eff_cpol};",
        f"                        half_cnt <= half_cnt + {hc_w}'d1;",
    ]
    if eff_cpha == 0:
        lines.append(f"                        rx_shift <= {rx_next_store};")
    else:
        lines += [
            f"                        mosi     <= {tx_cur_bit};",
            f"                        tx_shift <= {tx_next_shift};",
        ]
    lines += [
        "                    end else begin",
        f"                        sclk <= 1'b{eff_cpol};",
    ]
    if eff_cpha == 1:
        lines.append(f"                        rx_shift <= {rx_next_store};")
    lines += [
        f"                        if (half_cnt == {hc_w}'d{total_halves - 1}) begin",
        "                            active   <= 1'b0;",
        "                            cs_n     <= 1'b1;",
        "                            rx_valid <= 1'b1;",
        f"                            rx_data  <= {'sampled_rx' if eff_cpha == 1 else 'rx_shift'};",
        f"                            half_cnt <= {hc_w}'d0;",
        "                        end else begin",
        f"                            half_cnt <= half_cnt + {hc_w}'d1;",
    ]
    if eff_cpha == 0:
        lines += [
            f"                            mosi     <= {tx_cur_bit};",
            f"                            tx_shift <= {tx_next_shift};",
        ]
    lines += [
        "                        end",
        "                    end",
        "                end else begin",
        f"                    div_cnt <= div_cnt + {div_w}'d1;",
        "                end",
        "            end",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_spi_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    data_w: int = params["data_w"]
    cpol: int = params["cpol"]
    cpha: int = params["cpha"]
    clk_div: int = params["clk_div"]
    lsb_first: bool = params["lsb_first"]
    lsb_int = 1 if lsb_first else 0

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                 clk = 1'b0;
    reg                 rst = 1'b1;
    reg                 tx_valid = 1'b0;
    wire                tx_ready;
    reg  [{data_w - 1}:0] tx_data = {data_w}'d0;
    wire                rx_valid;
    wire [{data_w - 1}:0] rx_data;
    wire                busy;
    wire                sclk;
    wire                cs_n;
    wire                mosi;
    reg                 miso = 1'b0;

    {module_name} dut (
        .clk(clk), .rst(rst),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_data(tx_data),
        .rx_valid(rx_valid), .rx_data(rx_data), .busy(busy),
        .sclk(sclk), .cs_n(cs_n), .mosi(mosi), .miso(miso)
    );

    always #5 clk = ~clk;

    // Cycle-accurate reference SPI master + slave responder
    reg ref_active = 0;
    integer ref_div = 0, ref_half = 0;
    reg [{data_w - 1}:0] ref_tx_sh = 0, ref_rx_sh = 0, ref_rx_data = 0;
    reg ref_rx_val = 0, ref_sclk = 1'b{cpol}, ref_cs_n = 1'b1, ref_mosi = 1'b0;
    reg [{data_w - 1}:0] slave_word = 0;
    integer slave_bit = 0;

    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task step_cycle(input r_i, input tv_i, input [{data_w - 1}:0] td_i, input [{data_w - 1}:0] slv_next);
        reg [{data_w - 1}:0] n_rx;
        reg cur_miso;
        begin
            rst = r_i; tx_valid = tv_i; tx_data = td_i;
            // Drive deterministic miso bit corresponding to current bit slot
            if (ref_active) begin
                cur_miso = ({lsb_int} != 0) ? slave_word[slave_bit] : slave_word[{data_w - 1} - slave_bit];
            end else begin
                cur_miso = 1'b0;
            end
            miso = cur_miso;
            @(posedge clk);
            #1;
            if (r_i) begin
                ref_active = 0; ref_div = 0; ref_half = 0;
                ref_tx_sh = 0; ref_rx_sh = 0; ref_rx_val = 0; ref_rx_data = 0;
                ref_sclk = 1'b{cpol}; ref_cs_n = 1'b1; ref_mosi = 1'b0;
                slave_bit = 0;
            end else begin
                ref_rx_val = 0;
                if (!ref_active) begin
                    ref_sclk = 1'b{cpol}; ref_cs_n = 1'b1;
                    if (tv_i) begin
                        ref_active = 1; ref_cs_n = 1'b0; ref_div = 0; ref_half = 0; ref_rx_sh = 0;
                        slave_word = slv_next; slave_bit = 0;
                        if ({cpha} == 0) begin
                            ref_mosi = ({lsb_int} != 0) ? td_i[0] : td_i[{data_w - 1}];
                            ref_tx_sh = ({lsb_int} != 0) ? {{1'b0, td_i[{data_w - 1}:1]}} : {{td_i[{data_w - 2}:0], 1'b0}};
                        end else begin
                            ref_mosi = 1'b0;
                            ref_tx_sh = td_i;
                        end
                    end
                end else begin
                    if (ref_div == {clk_div - 1}) begin
                        ref_div = 0;
                        n_rx = ({lsb_int} != 0) ? {{cur_miso, ref_rx_sh[{data_w - 1}:1]}} : {{ref_rx_sh[{data_w - 2}:0], cur_miso}};
                        if (ref_half[0] == 1'b0) begin
                            ref_sclk = 1'b{1 - cpol};
                            ref_half = ref_half + 1;
                            if ({cpha} == 0) begin
                                ref_rx_sh = n_rx;
                            end else begin
                                ref_mosi = ({lsb_int} != 0) ? ref_tx_sh[0] : ref_tx_sh[{data_w - 1}];
                                ref_tx_sh = ({lsb_int} != 0) ? {{1'b0, ref_tx_sh[{data_w - 1}:1]}} : {{ref_tx_sh[{data_w - 2}:0], 1'b0}};
                            end
                        end else begin
                            ref_sclk = 1'b{cpol};
                            if ({cpha} == 1) ref_rx_sh = n_rx;
                            if (ref_half == {2 * data_w - 1}) begin
                                ref_active = 0; ref_cs_n = 1'b1; ref_rx_val = 1'b1;
                                ref_rx_data = ({cpha} == 1) ? n_rx : ref_rx_sh;
                                ref_half = 0; slave_bit = 0;
                            end else begin
                                ref_half = ref_half + 1;
                                slave_bit = slave_bit + 1;
                                if ({cpha} == 0) begin
                                    ref_mosi = ({lsb_int} != 0) ? ref_tx_sh[0] : ref_tx_sh[{data_w - 1}];
                                    ref_tx_sh = ({lsb_int} != 0) ? {{1'b0, ref_tx_sh[{data_w - 1}:1]}} : {{ref_tx_sh[{data_w - 2}:0], 1'b0}};
                                end
                            end
                        end
                    end else begin
                        ref_div = ref_div + 1;
                    end
                end
            end
            cycle_idx = cycle_idx + 1;
            checks = checks + 1;
            if (busy !== ref_active || tx_ready !== !ref_active || sclk !== ref_sclk ||
                cs_n !== ref_cs_n || (ref_active && mosi !== ref_mosi) ||
                rx_valid !== ref_rx_val || (ref_rx_val && rx_data !== ref_rx_data)) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rst=%0b,tv=%0b,td=0x%0h,miso=%0b expected=busy=%0b,cs_n=%0b,sclk=%0b,mosi=%0b,rv=%0b,rd=0x%0h got=busy=%0b,cs_n=%0b,sclk=%0b,mosi=%0b,rv=%0b,rd=0x%0h",
                        cycle_idx, r_i, tv_i, td_i, cur_miso,
                        ref_active, ref_cs_n, ref_sclk, ref_mosi, ref_rx_val, ref_rx_data,
                        busy, cs_n, sclk, mosi, rx_valid, rx_data);
                end
            end
        end
    endtask

    integer t, c;
    reg [{data_w - 1}:0] txw, rxw;
    initial begin
        step_cycle(1'b1, 1'b0, {data_w}'d0, {data_w}'d0);
        step_cycle(1'b1, 1'b1, {data_w}'h5a, {data_w}'ha5);
        // Idle check
        step_cycle(1'b0, 1'b0, {data_w}'d0, {data_w}'d0);
        // Run 6 full SPI transactions (back-to-back and spaced)
        for (t = 0; t < 6; t = t + 1) begin
            lfsr = next_rng(lfsr);
            txw = lfsr[{data_w - 1}:0];
            lfsr = next_rng(lfsr);
            rxw = lfsr[{data_w - 1}:0];
            step_cycle(1'b0, 1'b1, txw, rxw);
            for (c = 0; c < {2 * data_w * clk_div + 2}; c = c + 1) begin
                step_cycle(1'b0, 1'b0, {data_w}'d0, {data_w}'d0);
            end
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


def _render_uart_rtl(module_name: str, params: dict[str, Any], bug_tags: tuple[str, ...] = ()) -> str:
    data_w: int = params["data_w"]
    baud_div: int = params["baud_div"]
    parity: str = params["parity"]
    stop_bits: int = params["stop_bits"]

    has_parity = parity != "none"
    total_bits = 1 + data_w + (1 if has_parity else 0) + stop_bits
    baud_w = max(2, baud_div.bit_length())
    bit_w = max(2, total_bits.bit_length())
    rx_idx_w = max(2, data_w.bit_length())

    baud_term = baud_div if ("uart_baud_off_by_one" in bug_tags) else (baud_div - 1)
    msb_bug = "uart_msb_first_tx" in bug_tags
    par_stop_bug = "uart_wrong_parity_or_stop" in bug_tags

    ports = _uart_ports(data_w)
    header = [f"module {module_name} ("]
    for idx, p in enumerate(ports):
        comma = "," if idx < len(ports) - 1 else ""
        header.append(f"    {p.decl()}{comma}")
    header.append(");")

    if msb_bug:
        rev_tx = "{" + ", ".join(f"tx_data[{i}]" for i in range(data_w)) + "}"
        tx_payload_expr = rev_tx
    else:
        tx_payload_expr = "tx_data"

    if has_parity:
        if parity == "even":
            par_bit_expr = "~(^tx_data)" if par_stop_bug else "(^tx_data)"
        else:
            par_bit_expr = "(^tx_data)" if par_stop_bug else "~(^tx_data)"
        frame_expr = f"{{{{{stop_bits}{{1'b1}}}}, {par_bit_expr}, {tx_payload_expr}}}"
    else:
        stop_val = f"{{{stop_bits}{{1'b0}}}}" if par_stop_bug else f"{{{stop_bits}{{1'b1}}}}"
        frame_expr = f"{{{stop_val}, {tx_payload_expr}}}"

    rem_bits = total_bits - 1
    half_baud = (baud_div // 2) - 1
    lines = header + [
        "    // TX state",
        "    reg                     tx_busy;",
        f"    reg  [{baud_w - 1}:0] tx_baud;",
        f"    reg  [{bit_w - 1}:0] tx_bit_idx;",
        f"    reg  [{rem_bits - 1}:0] tx_shift;",
        "    assign tx_ready = !tx_busy;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            tx_busy    <= 1'b0;",
        f"            tx_baud    <= {baud_w}'d0;",
        f"            tx_bit_idx <= {bit_w}'d0;",
        f"            tx_shift   <= {{{rem_bits}{{1'b1}}}};",
        "            tx_serial  <= 1'b1;",
        "        end else begin",
        "            if (!tx_busy) begin",
        "                tx_serial <= 1'b1;",
        "                if (tx_valid) begin",
        "                    tx_busy    <= 1'b1;",
        f"                    tx_baud    <= {baud_w}'d0;",
        f"                    tx_bit_idx <= {bit_w}'d0;",
        f"                    tx_shift   <= {frame_expr};",
        "                    tx_serial  <= 1'b0;",
        "                end",
        "            end else begin",
        f"                if (tx_baud == {baud_w}'d{baud_term}) begin",
        f"                    tx_baud <= {baud_w}'d0;",
        f"                    if (tx_bit_idx == {bit_w}'d{total_bits - 1}) begin",
        "                        tx_busy    <= 1'b0;",
        f"                        tx_bit_idx <= {bit_w}'d0;",
        "                        tx_serial  <= 1'b1;",
        "                    end else begin",
        f"                        tx_bit_idx <= tx_bit_idx + {bit_w}'d1;",
        f"                        tx_shift   <= {{1'b1, tx_shift[{rem_bits - 1}:1]}};",
        "                        tx_serial  <= tx_shift[0];",
        "                    end",
        "                end else begin",
        f"                    tx_baud <= tx_baud + {baud_w}'d1;",
        "                end",
        "            end",
        "        end",
        "    end",
        "",
        "    // RX state",
        "    localparam [2:0] RX_IDLE   = 3'd0;",
        "    localparam [2:0] RX_START  = 3'd1;",
        "    localparam [2:0] RX_DATA   = 3'd2;",
        *(["    localparam [2:0] RX_PARITY = 3'd3;"] if has_parity else []),
        "    localparam [2:0] RX_STOP   = 3'd4;",
        "",
        "    reg [2:0]               rx_state;",
        f"    reg [{baud_w - 1}:0] rx_baud;",
        f"    reg [{rx_idx_w - 1}:0] rx_bit_idx;",
        f"    reg [{data_w - 1}:0] rx_shift;",
        "    reg                     rx_p_err_lat;",
        "    reg                     rx_f_err_lat;",
        "    reg [1:0]               rx_stop_cnt;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            rx_state      <= RX_IDLE;",
        f"            rx_baud       <= {baud_w}'d0;",
        f"            rx_bit_idx    <= {rx_idx_w}'d0;",
        f"            rx_shift      <= {data_w}'d0;",
        "            rx_p_err_lat  <= 1'b0;",
        "            rx_f_err_lat  <= 1'b0;",
        "            rx_stop_cnt   <= 2'd0;",
        "            rx_valid      <= 1'b0;",
        f"            rx_data       <= {data_w}'d0;",
        "            rx_parity_err <= 1'b0;",
        "            rx_frame_err  <= 1'b0;",
        "        end else begin",
        "            rx_valid <= 1'b0;",
        "            case (rx_state)",
        "                RX_IDLE: begin",
        "                    if (!rx_serial) begin",
        "                        rx_state     <= RX_START;",
        f"                        rx_baud      <= {baud_w}'d0;",
        "                        rx_p_err_lat <= 1'b0;",
        "                        rx_f_err_lat <= 1'b0;",
        "                        rx_stop_cnt  <= 2'd0;",
        "                    end",
        "                end",
        "                RX_START: begin",
        f"                    if (rx_baud == {baud_w}'d{half_baud}) begin",
        f"                        rx_baud <= {baud_w}'d0;",
        "                        if (!rx_serial) begin",
        "                            rx_state   <= RX_DATA;",
        f"                            rx_bit_idx <= {rx_idx_w}'d0;",
        f"                            rx_shift   <= {data_w}'d0;",
        "                        end else begin",
        "                            rx_state <= RX_IDLE;",
        "                        end",
        "                    end else begin",
        f"                        rx_baud <= rx_baud + {baud_w}'d1;",
        "                    end",
        "                end",
        "                RX_DATA: begin",
        f"                    if (rx_baud == {baud_w}'d{baud_div - 1}) begin",
        f"                        rx_baud  <= {baud_w}'d0;",
        f"                        rx_shift <= {{rx_serial, rx_shift[{data_w - 1}:1]}};",
        f"                        if (rx_bit_idx == {rx_idx_w}'d{data_w - 1}) begin",
        f"                            rx_state   <= {'RX_PARITY' if has_parity else 'RX_STOP'};",
        f"                            rx_bit_idx <= {rx_idx_w}'d0;",
        "                        end else begin",
        f"                            rx_bit_idx <= rx_bit_idx + {rx_idx_w}'d1;",
        "                        end",
        "                    end else begin",
        f"                        rx_baud <= rx_baud + {baud_w}'d1;",
        "                    end",
        "                end",
    ]
    if has_parity:
        exp_par = "(^rx_shift)" if parity == "even" else "~(^rx_shift)"
        lines += [
            "                RX_PARITY: begin",
            f"                    if (rx_baud == {baud_w}'d{baud_div - 1}) begin",
            f"                        rx_baud      <= {baud_w}'d0;",
            f"                        rx_p_err_lat <= (rx_serial != {exp_par});",
            "                        rx_state     <= RX_STOP;",
            "                    end else begin",
            f"                        rx_baud <= rx_baud + {baud_w}'d1;",
            "                    end",
            "                end",
        ]
    lines += [
        "                RX_STOP: begin",
        f"                    if (rx_baud == {baud_w}'d{baud_div - 1}) begin",
        f"                        rx_baud <= {baud_w}'d0;",
        f"                        if (rx_stop_cnt == 2'd{stop_bits - 1}) begin",
        "                            rx_valid      <= 1'b1;",
        "                            rx_data       <= rx_shift;",
        "                            rx_parity_err <= rx_p_err_lat;",
        "                            rx_frame_err  <= rx_f_err_lat | (~rx_serial);",
        "                            rx_state      <= RX_IDLE;",
        "                            rx_stop_cnt   <= 2'd0;",
        "                        end else begin",
        "                            rx_f_err_lat <= rx_f_err_lat | (~rx_serial);",
        "                            rx_stop_cnt  <= rx_stop_cnt + 2'd1;",
        "                        end",
        "                    end else begin",
        f"                        rx_baud <= rx_baud + {baud_w}'d1;",
        "                    end",
        "                end",
        "                default: rx_state <= RX_IDLE;",
        "            endcase",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _render_uart_tb(module_name: str, params: dict[str, Any], tb_seed: int) -> str:
    data_w: int = params["data_w"]
    baud_div: int = params["baud_div"]
    parity: str = params["parity"]
    stop_bits: int = params["stop_bits"]
    has_parity = parity != "none"
    total_bits = 1 + data_w + (1 if has_parity else 0) + stop_bits
    has_par_int = 1 if has_parity else 0
    odd_par_int = 1 if parity == "odd" else 0

    return f"""`timescale 1ns/1ps
module tb_{module_name};
    reg                 clk = 1'b0;
    reg                 rst = 1'b1;
    reg                 tx_valid = 1'b0;
    wire                tx_ready;
    reg  [{data_w - 1}:0] tx_data = {data_w}'d0;
    wire                tx_serial;
    reg                 rx_drive = 1'b1;
    reg                 loopback = 1'b0;
    wire                rx_serial = loopback ? tx_serial : rx_drive;
    wire                rx_valid;
    wire [{data_w - 1}:0] rx_data;
    wire                rx_parity_err;
    wire                rx_frame_err;

    {module_name} dut (
        .clk(clk), .rst(rst),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_data(tx_data), .tx_serial(tx_serial),
        .rx_serial(rx_serial), .rx_valid(rx_valid), .rx_data(rx_data),
        .rx_parity_err(rx_parity_err), .rx_frame_err(rx_frame_err)
    );

    always #5 clk = ~clk;

    integer cycle_idx = 0;
    integer checks = 0;
    integer mismatches = 0;
    reg [31:0] lfsr = 32'h{(tb_seed & 0xFFFFFFFF) | 1:08x};

    function [31:0] next_rng(input [31:0] s);
        begin
            next_rng = {{s[30:0], s[31] ^ s[21] ^ s[1] ^ s[0]}};
        end
    endfunction

    task tick;
        begin
            @(posedge clk);
            #1;
            cycle_idx = cycle_idx + 1;
        end
    endtask

    task test_tx_byte(input [{data_w - 1}:0] byte_val);
        reg [{total_bits - 1}:0] exp_frame;
        reg pbit;
        integer b, d;
        begin
            pbit = ({odd_par_int} != 0) ? ~(^byte_val) : (^byte_val);
            if ({has_par_int} != 0)
                exp_frame = {{{{{stop_bits}{{1'b1}}}}, pbit, byte_val, 1'b0}};
            else
                exp_frame = {{{{{stop_bits}{{1'b1}}}}, byte_val, 1'b0}};

            tx_valid = 1'b1; tx_data = byte_val;
            tick();
            tx_valid = 1'b0;
            for (b = 0; b < {total_bits}; b = b + 1) begin
                for (d = 0; d < {baud_div}; d = d + 1) begin
                    checks = checks + 1;
                    if (tx_serial !== exp_frame[b] || tx_ready !== 1'b0) begin
                        mismatches = mismatches + 1;
                        if (mismatches <= 8) begin
                            $display("MISMATCH cycle=%0d inputs=tx_byte=0x%0h,bit=%0d,sub=%0d expected=tx_serial=%0b,tx_ready=0 got=tx_serial=%0b,tx_ready=%0b",
                                cycle_idx, byte_val, b, d, exp_frame[b], tx_serial, tx_ready);
                        end
                    end
                    if (!(b == {total_bits - 1} && d == {baud_div - 1})) tick();
                end
            end
            tick();
            checks = checks + 1;
            if (tx_ready !== 1'b1 || tx_serial !== 1'b1) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=tx_done expected=tx_serial=1,tx_ready=1 got=tx_serial=%0b,tx_ready=%0b",
                        cycle_idx, tx_serial, tx_ready);
                end
            end
        end
    endtask

    task test_rx_frame(input [{data_w - 1}:0] byte_val, input bad_par, input bad_stop);
        reg [{total_bits - 1}:0] frame;
        reg pbit, saw_valid;
        reg [{data_w - 1}:0] got_data;
        reg got_pe, got_fe;
        integer b, d;
        begin
            loopback = 1'b0;
            pbit = (({odd_par_int} != 0) ? ~(^byte_val) : (^byte_val)) ^ bad_par;
            if ({has_par_int} != 0)
                frame = {{{{{stop_bits}{{1'b1}}}} ^ (bad_stop ? {stop_bits}'d1 : {stop_bits}'d0), pbit, byte_val, 1'b0}};
            else
                frame = {{{{{stop_bits}{{1'b1}}}} ^ (bad_stop ? {stop_bits}'d1 : {stop_bits}'d0), byte_val, 1'b0}};

            saw_valid = 1'b0; got_data = 0; got_pe = 0; got_fe = 0;
            for (b = 0; b < {total_bits}; b = b + 1) begin
                rx_drive = frame[b];
                for (d = 0; d < {baud_div}; d = d + 1) begin
                    tick();
                    if (rx_valid) begin
                        saw_valid = 1'b1; got_data = rx_data; got_pe = rx_parity_err; got_fe = rx_frame_err;
                    end
                end
            end
            rx_drive = 1'b1;
            for (d = 0; d < {baud_div}; d = d + 1) begin
                tick();
                if (rx_valid) begin
                    saw_valid = 1'b1; got_data = rx_data; got_pe = rx_parity_err; got_fe = rx_frame_err;
                end
            end
            checks = checks + 1;
            if (!saw_valid || got_data !== byte_val || got_pe !== (bad_par && ({has_par_int} != 0)) || got_fe !== bad_stop) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=rx_byte=0x%0h,bad_par=%0b,bad_stop=%0b expected=valid=1,data=0x%0h,pe=%0b,fe=%0b got=valid=%0b,data=0x%0h,pe=%0b,fe=%0b",
                        cycle_idx, byte_val, bad_par, bad_stop,
                        byte_val, (bad_par && ({has_par_int} != 0)), bad_stop,
                        saw_valid, got_data, got_pe, got_fe);
                end
            end
        end
    endtask

    integer t, c;
    reg [{data_w - 1}:0] w;
    reg lb_seen;
    reg [{data_w - 1}:0] lb_data;
    reg lb_pe, lb_fe;
    initial begin
        rst = 1'b1; tx_valid = 1'b0; rx_drive = 1'b1; loopback = 1'b0;
        tick(); tick();
        rst = 1'b0;
        tick();

        // 1. Direct TX bit-accurate checks
        for (t = 0; t < 3; t = t + 1) begin
            lfsr = next_rng(lfsr);
            test_tx_byte(lfsr[{data_w - 1}:0]);
        end

        // 2. Direct RX checks (clean, parity error, framing error)
        lfsr = next_rng(lfsr);
        test_rx_frame(lfsr[{data_w - 1}:0], 1'b0, 1'b0);
        if ({has_par_int} != 0) begin
            lfsr = next_rng(lfsr);
            test_rx_frame(lfsr[{data_w - 1}:0], 1'b1, 1'b0);
        end
        lfsr = next_rng(lfsr);
        test_rx_frame(lfsr[{data_w - 1}:0], 1'b0, 1'b1);

        // 3. Full TX -> RX loopback
        loopback = 1'b1;
        for (t = 0; t < 3; t = t + 1) begin
            lfsr = next_rng(lfsr);
            w = lfsr[{data_w - 1}:0];
            tx_valid = 1'b1; tx_data = w;
            tick();
            tx_valid = 1'b0;
            lb_seen = 1'b0; lb_data = 0; lb_pe = 0; lb_fe = 0;
            for (c = 0; c < {(total_bits + 2) * baud_div}; c = c + 1) begin
                tick();
                if (rx_valid) begin
                    lb_seen = 1'b1; lb_data = rx_data; lb_pe = rx_parity_err; lb_fe = rx_frame_err;
                end
            end
            checks = checks + 1;
            if (!lb_seen || lb_data !== w || lb_pe !== 1'b0 || lb_fe !== 1'b0) begin
                mismatches = mismatches + 1;
                if (mismatches <= 8) begin
                    $display("MISMATCH cycle=%0d inputs=loopback_byte=0x%0h expected=valid=1,data=0x%0h,pe=0,fe=0 got=valid=%0b,data=0x%0h,pe=%0b,fe=%0b",
                        cycle_idx, w, w, lb_seen, lb_data, lb_pe, lb_fe);
                end
            end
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
    # SPI master parameter space: 3 * 2 * 2 * 3 * 2 = 72
    for data_w in (8, 12, 16):
        for cpol in (0, 1):
            for cpha in (0, 1):
                for clk_div in (2, 3, 4):
                    for lsb_first in (False, True):
                        grid.append(
                            {
                                "protocol": "spi_master",
                                "data_w": data_w,
                                "cpol": cpol,
                                "cpha": cpha,
                                "clk_div": clk_div,
                                "lsb_first": lsb_first,
                            }
                        )
    # UART TX/RX parameter space: 2 * 3 * 3 * 2 = 36
    for data_w in (7, 8):
        for baud_div in (4, 6, 8):
            for parity in ("none", "even", "odd"):
                for stop_bits in (1, 2):
                    grid.append(
                        {
                            "protocol": "uart_txrx",
                            "data_w": data_w,
                            "baud_div": baud_div,
                            "parity": parity,
                            "stop_bits": stop_bits,
                        }
                    )
    return grid


def sample_ood_params(rng: random.Random) -> dict[str, Any]:
    proto = rng.choice(["spi_master", "uart_txrx"])
    if proto == "spi_master":
        return {
            "protocol": "spi_master",
            "data_w": rng.choice([8, 10, 12, 16]),
            "cpol": rng.choice([0, 1]),
            "cpha": rng.choice([0, 1]),
            "clk_div": rng.choice([2, 3, 4, 5, 6]),
            "lsb_first": rng.choice([False, True]),
        }
    return {
        "protocol": "uart_txrx",
        "data_w": rng.choice([7, 8]),
        "baud_div": rng.choice([4, 6, 8, 10, 12]),
        "parity": rng.choice(["none", "even", "odd"]),
        "stop_bits": rng.choice([1, 2]),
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
    proto: str = params["protocol"]
    if proto == "spi_master":
        data_w: int = params["data_w"]
        cpol: int = params["cpol"]
        cpha: int = params["cpha"]
        clk_div: int = params["clk_div"]
        lsb_first: bool = params["lsb_first"]
        spi_mode = (cpol << 1) | cpha
        module_name = f"spi_master_m{spi_mode}_{data_w}b_d{clk_div}_{'lsb' if lsb_first else 'msb'}"
        ports = _spi_ports(data_w)
        gold_rtl = _render_spi_rtl(module_name, params)
        bug_tags: tuple[str, ...] = ()
        if mode == "design_from_spec":
            starter_code = build_stub_rtl(module_name, ports)
        else:
            n_bugs = 2 if difficulty == "hard" else 1
            bug_tags = tuple(sorted(rng.sample(list(SPI_BUGS), n_bugs)))
            starter_code = _render_spi_rtl(module_name, params, bug_tags=bug_tags)
        testbench_sv = _render_spi_tb(module_name, params, rng.randint(1, 0x7FFFFFFE))
        title = f"SPI Master Mode {spi_mode} (CPOL={cpol}, CPHA={cpha}, {data_w}-bit, div={clk_div})"
        cpha_desc = (
            "CPHA=0: drive first MOSI bit immediately when `cs_n` goes low; sample MISO on leading SCLK edge (`CPOL -> !CPOL`), shift next MOSI bit on trailing SCLK edge (`!CPOL -> CPOL`)."
            if cpha == 0
            else "CPHA=1: drive MOSI on leading SCLK edge (`CPOL -> !CPOL`); sample MISO on trailing SCLK edge (`!CPOL -> CPOL`)."
        )
        spec_bullets = [
            f"Synchronous active-high reset `rst` sets `cs_n <= 1`, `sclk <= {cpol}` (CPOL), `active <= 0`, `rx_valid <= 0`, `rx_data <= 0`, `mosi <= 0`.",
            "Idle: `busy = 0`, `tx_ready = 1`, `cs_n = 1`, `sclk = CPOL`. On `tx_valid && tx_ready`: assert `cs_n <= 0`, `busy = 1`, `tx_ready = 0`.",
            f"SCLK half-period is `CLK_DIV = {clk_div}` system clock cycles (toggles every {clk_div} cycles, {2 * data_w} half-periods total for {data_w} bits).",
            f"Bit order: {'LSB-first' if lsb_first else 'MSB-first'} for both MOSI transmit and MISO receive.",
            cpha_desc,
            "On the final trailing edge, return `cs_n <= 1`, `sclk <= CPOL`, `busy = 0`, and pulse `rx_valid <= 1` for 1 cycle with `rx_data` holding all received bits.",
        ]
    else:
        data_w = params["data_w"]
        baud_div: int = params["baud_div"]
        parity: str = params["parity"]
        stop_bits: int = params["stop_bits"]
        module_name = f"uart_{data_w}b_b{baud_div}_{parity}_{stop_bits}s"
        ports = _uart_ports(data_w)
        gold_rtl = _render_uart_rtl(module_name, params)
        bug_tags = ()
        if mode == "design_from_spec":
            starter_code = build_stub_rtl(module_name, ports)
        else:
            n_bugs = 2 if difficulty == "hard" else 1
            bug_tags = tuple(sorted(rng.sample(list(UART_BUGS), n_bugs)))
            starter_code = _render_uart_rtl(module_name, params, bug_tags=bug_tags)
        testbench_sv = _render_uart_tb(module_name, params, rng.randint(1, 0x7FFFFFFE))
        title = f"UART TX/RX Controller ({data_w}-bit, baud_div={baud_div}, parity={parity}, {stop_bits} stop)"
        par_desc = (
            "No parity bit (`rx_parity_err` is always 0)."
            if parity == "none"
            else f"{parity.capitalize()} parity bit after data bits (`{'^data' if parity == 'even' else '~(^data)'}`); RX flags `rx_parity_err = 1` on mismatch."
        )
        spec_bullets = [
            "Synchronous active-high reset `rst` sets `tx_serial <= 1`, `tx_ready = 1`, `rx_valid <= 0`, `rx_data <= 0`, `rx_parity_err <= 0`, `rx_frame_err <= 0`.",
            f"Bit period is `BAUD_DIV = {baud_div}` clock cycles per serial bit.",
            f"TX: when `tx_valid && tx_ready`, transmit start bit (`0`), `{data_w}` data bits LSB-first, optional parity, and `{stop_bits}` stop bit(s) (`1`). Hold `tx_ready = 0` during transmission, returning `tx_ready = 1` and `tx_serial = 1` once the final stop bit completes.",
            par_desc,
            f"RX: detect start bit (`rx_serial == 0`), wait `{baud_div // 2}` cycles to verify start bit center is still `0`, then sample every `{baud_div}` cycles for `{data_w}` data bits (LSB-first), optional parity bit, and `{stop_bits}` stop bit(s). On the final stop bit sample, pulse `rx_valid <= 1` for 1 cycle with `rx_data`, `rx_parity_err`, and `rx_frame_err` (1 if any stop bit sampled low).",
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
