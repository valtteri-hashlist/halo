# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

Base `Qwen/Qwen3-8B` (`enable_thinking: false`) passes `6.14%` (`21/342`) on multi-turn Verilog-2001 RTL design with `87.7%` (`100/114`) of eval tasks in the `0/3` dead-start regime. Under 1-bit scalar GRPO on 4x H100, `70.3%` of training prompt groups have zero reward variance (`sampling/degenerate_group_frac = 0.7028`) and are dropped, stalling at `10.82%` overall and cutting `fixed_eval` pass@3 from `18.33%` to `13.33%`.

We added Turn-Causal Env-SDPG in `halo/trainers/grpo/environmental/loss/causal_sdpg.py` on our clean-room Apache-2.0 RTL environment verified by Verilator, Icarus Verilog, and Yosys. It combines user-turn boundary hindsight splicing, `sdpg_exclude_tools`, `sdpg_mask_control_tokens`, `sdpg_gate_mode: zero_only`, and `sdpg_feedback_scope: next_edit`, reducing training degenerate groups to `0.6556`.

## Result

We ran a strict 1-variable ablation on identical 4x H100 hardware (seed `42`, 60 steps, `train_clean_114.jsonl`, zero eval overlap) and lead with matched final Step 60 checkpoints (no post-hoc checkpoint pick). Paired tests use one-sided stratified sign-flip (`50k`) and task-clustered bootstrap (`20k`), reporting `max(p_boot, p_flip)` via `uv run --no-project --with numpy python3 competition/halo_rtl/scripts/paired_bootstrap.py <A> <B>`.

- Standard 114-task eval (342 eps): Base `6.14%` -> Arm 2 Step 60 `14.04%` (`+7.89 pts [+2.92, +13.45]`, `p = 0.0031`) vs Arm 1 Step 60 `10.82%` (Arm 2 vs Arm 1 `+3.22 pts [+0.58, +6.14]`, `W/T/L=11/100/3`, `p = 0.0197`)
- `fixed_eval` (60 tasks): Base `8.89% / 18.33%` -> Arm 2 Step 60 `16.11% / 21.67%` vs Arm 1 `11.11% / 13.33%` (`+5.00 pts`, `W/T/L=8/52/0`, `p = 0.0038`), `lint_clean` `32.22% -> 50.00%`, `synth_clean` `71.11%`, tokens `51,193.8` vs Arm 1 `54,346.8`
- `ood_family` `dsp_pipe` (36 tasks): `3.70% -> 9.26%` vs Arm 1 `10.19%` (`p = 0.8107`). `fresh_ood_s9999` (18 tasks): `1.85% -> 16.67%` vs Arm 1 `11.11%` (`p = 0.4999`)
- Preregistered fresh-items `set_q` (120 out-of-range tasks, 360 eps, `sha256=4794d8af`): Base `3.89%` (`14/360`) -> Arm 2 Step 60 `12.50%` (`45/360`, `+8.61 pts [+4.17, +13.33]`, `p = 0.0002`) vs Arm 1 Step 60 `10.56%` (`38/360`, Arm 2 vs Arm 1 `+1.94 pts [-1.67, +5.56]`, `W/T/L=13/101/6`, `p = 0.1857`), `pass@3` `18.33%` vs `14.17%`, `lint_clean` `45.8%` vs `39.2%`, `synth_clean` `70.8%` vs `65.6%`, tokens `50,117.8` vs `54,247.8` (`-7.6%`)
- General non-regression (40 items): Base `95.0%` -> Arm 2 Step 60 `95.0%` vs Arm 1 `92.5%`. Zero-tool failures: `7.02% -> 4.97%`
- Secondary post-hoc checkpoint (`Step 40`, 153 min): `14.33%` all-342 (`+3.51 pts` vs Arm 1 Step 60, `p = 0.0058`), `12.78%` on `set_q` (`+2.22 pts`, `p = 0.1306`)

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_qwen3.sh competition/halo_rtl/configs/qwen3-8b-rtl-causal-sdpg-turn-causal.yaml train_clean_114.jsonl ./outputs/ft-hf
bash competition/halo_rtl/scripts/repro_eval_qwen3.sh valtteri-hashlist/halo-qwen3-8b-causal-sdpg-rtl ./outputs/eval-qwen3 false 4096
```

Trained on 4x H100 80GB (1 vLLM + 3 FSDP2 trainer ranks) in 227 minutes to `checkpoint-60`.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `Qwen/Qwen3-8B`: `https://huggingface.co/Qwen/Qwen3-8B`

## Limits

Matched Step 60 beats 1-bit GRPO on standard `all-342` (`p = 0.0197`) and `fixed_eval` (`p = 0.0038`), but does not beat Arm 1 on `ood_family` (`p = 0.8107`) or `fresh_ood_s9999` (`p = 0.4999`). On preregistered fresh `set_q`, Turn-Causal triples base (`p = 0.0002`) and trends above Arm 1 (`+1.94 pts`, `13W/6L`, `-7.6%` tokens), yet does not clear `p <= 0.05` (`p = 0.1857`) because `protocol_fsm`, `rr_arbiter`, and `sync_fifo` stay at `0%` for all arms.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
