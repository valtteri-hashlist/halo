# `halo_rtl` — Clean-Room Multi-Turn Hardware Design & Verification RL Environment

Apache-2.0 open-source multi-turn RTL RL environment, deterministic fresh-item generator, White Circle anti-Goodhart policies, Firecrawl spec ingestion helper, and reproducible 3-seed evaluation harness designed as a drop-in module under `competition/halo_rtl/` in Halo.

## Hardware Families (6 Clean-Room Parameterized Families)

| Family | Split Role | Parameterized Hardware Space |
|---|---|---|
| `sync_fifo` | Train / Eval / Fresh OOD | Synchronous FIFO: `data_w`, `depth`, FWFT vs registered read, `almost_full`/`almost_empty`, overflow/underflow guards |
| `skid_pipe` | Train / Eval / Fresh OOD | Zero-bubble valid/ready skid buffer, 1:R stream upsizer, R:1 stream downsizer (`keep`/`last`, little/big-endian) |
| `rr_arbiter` | Train / Eval / Fresh OOD | N-way round-robin / masked priority arbiter (`N=4..16`, comb vs reg grant, lock/hold mode, mask, one-hot invariant) |
| `crc_engine` | Train / Eval / Fresh OOD | Single-cycle parallel CRC generator/checker (8/16/32-bit open polynomials, `data_w` 8/16, init/xorout/reflect/check) |
| `protocol_fsm` | Train / Eval / Fresh OOD | SPI Master (CPOL/CPHA modes 0-3, width, divider, MSB/LSB) & UART TX/RX controller (baud divider, parity, stop bits) |
| `dsp_pipe` | Held-Out OOD Family / Fresh OOD | Saturating/rounding MAC, symmetric pre-adder FIR filter, pipelined barrel-shifter + saturating ALU |

Each family supports both **design-from-spec** and **debug-and-repair** (injected off-by-one, missing reset, endianness, protocol timing, latch inference, and saturation bugs) across `easy` / `medium` / `hard` difficulties.

## Quickstart

Generate & verify all standard splits (`train`: 240, `eval`: 60 disjoint parameterizations, `ood_family`: 36 held-out `dsp_pipe`):

```bash
python3 -m halo_rtl.generator --split all --seed 2026 --out-dir datasets --verify
```

Generate fresh unseen OOD items from any seed (with contamination checks):

```bash
python3 -m halo_rtl.generator --split ood --seed 9999 --count 30 \
  --check-against datasets/train.jsonl datasets/eval.jsonl datasets/ood_family.jsonl --verify
```

Run reproducible 3-seed evaluation against any OpenAI-compatible / vLLM endpoint:

```bash
python3 -m halo_rtl.eval_rtl \
  --backend openai --base-url http://127.0.0.1:8000/v1 --model <served-model> \
  --eval-jsonl datasets/eval.jsonl --ood-family-jsonl datasets/ood_family.jsonl \
  --fresh-seed 9999 --fresh-count 18 --seeds 101 202 303 \
  --out-json eval_results.json --out-md eval_results.md
```

Run local real-EDA test suite (`verilator`, `iverilog`/`vvp`, `yosys`):

```bash
python3 -m unittest discover -s tests -v
```

## Halo Integration & Causal Env-SDPG

Import `halo_rtl` in your Halo training/eval wrapper to register `"halo_rtl"` via `register_environment("halo_rtl", ...)`.

- Dataset `context_fields`: `["module_name", "testbench_sv", "starter_code", "family", "mode", "difficulty"]`, with `gold_rtl` stored in `answer`.
- Native tools: `write_rtl(code)`, `run_lint()`, `run_sim()`, `run_synth()`, `submit_rtl()`.
- `_grade_episode` runs strict `verilator --lint-only -Wall`, `iverilog` + `vvp` against the hidden testbench (never placed in the agent workspace), `yosys` (`proc; opt; check -assert; stat`) for zero latches/loops/undriven nets, and static anti-hack hygiene, populating `trajectory.info["sdpg_feedback"]` with compact causal diagnostics for Causal Env-SDPG teacher conditioning.
- Anti-Goodhart White Circle policies: `halo_rtl/whitecircle_rtl_policies.json` (`view: full`).
