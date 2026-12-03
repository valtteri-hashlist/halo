# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

Base `Qwen/Qwen3-8B` with `enable_thinking: false` passes `6.14%` of episodes across 342 runs on multi-turn Verilog-2001 RTL design. Under standard 1-bit scalar GRPO on 4x H100, most training prompt groups have zero reward variance and get dropped. Training then stalls at `10.82%` overall by Step 40 and drops `fixed_eval` pass@3 from `18.33%` down to `13.33%` at Step 60.

We added Turn-Causal Env-SDPG to Halo in `halo/trainers/grpo/environmental/loss/causal_sdpg.py` with our clean-room Apache-2.0 RTL environment verified by Verilator, Icarus Verilog, and Yosys. It combines user-turn boundary hindsight splicing, `sdpg_exclude_tools` to keep hindsight off verification tools, `sdpg_mask_control_tokens` to protect `<think>` and `<tool_call>` delimiters, `sdpg_gate_mode: zero_only` for dead-start-only gating, and `sdpg_feedback_scope: next_edit` for turn-level causal credit attribution.

## Result

We ran a 1-variable controlled ablation on identical 4x H100 hardware with seed `42` over 114 audited clean-room RTL tasks in `train_clean_114.jsonl` with zero eval overlap, and evaluated all arms over 3 seeds `101`, `202`, and `303` with `enable_thinking=false`, `max_turns=12`, `temperature=0.6`, and `max_tokens=4096`. Turn-Causal Env-SDPG at Step 40 beat 60-step 1-bit GRPO on every split at fewer tokens and zero general regression, and kept climbing on `fixed_eval` to `16.11% / 21.67%` at Step 60.

- All 342 episodes: Base `6.14%` -> Arm 2 Step 40 `14.33%` and Step 60 `14.04%` vs Arm 1 Step 60 `10.82%`
- `fixed_eval`: Base `8.89% / 18.33%` -> Arm 2 Step 40 `15.00% / 20.00%` and Step 60 `16.11% / 21.67%` vs Arm 1 Step 60 `11.11% / 13.33%`, `lint_clean` `32.22% -> 48.89%`, tokens `48,596.6` vs Arm 1 `54,346.8`, `crc_engine` `2.78% -> 11.11%`, `sync_fifo` `11.11% -> 19.44%`
- `ood_family` `dsp_pipe`: Base `3.70% / 5.56%` -> Arm 2 Step 40 `11.11% / 16.67%` vs Arm 1 Step 60 `10.19% / 19.44%`, `lint_clean` `37.04% -> 50.00%`, tokens `49,298.2 -> 48,179.4`
- `fresh_ood_s9999`: Base `1.85% / 5.56%` -> Arm 2 Step 40 `18.52% / 22.22%` and Step 60 `16.67%` vs Arm 1 Step 60 `11.11% / 11.11%`, `lint_clean` `38.89% -> 59.26%`, `synth_clean` `75.93% -> 81.48%`
- General non-regression across 40 items: Base `95.0%` -> Arm 2 Step 40 and Step 60 `95.0%` vs Arm 1 Step 60 `92.5%`
- Blind Nebius A/B with `openai/gpt-oss-120b`: Step 40 vs Base `17W/7L/6T` with `code_quality` `+0.43` and `reasoning_conciseness` `+0.37`
- White Circle 6-policy anti-Goodhart audit: `0` passed-and-flagged passes across 12 stratified Step 40 episodes

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_qwen3.sh competition/halo_rtl/configs/qwen3-8b-rtl-causal-sdpg-turn-causal.yaml train_clean_114.jsonl ./outputs/ft-hf
```

Evaluate with:

```bash
bash competition/halo_rtl/scripts/repro_eval_qwen3.sh valtteri-hashlist/halo-qwen3-8b-causal-sdpg-rtl ./outputs/eval-qwen3 false 4096
```

Trained on 4x H100 80GB GPUs with 1 vLLM server and 3 FSDP2 trainer ranks in 153 minutes to `checkpoint-40` and 227 minutes to `checkpoint-60`.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `Qwen/Qwen3-8B`: `https://huggingface.co/Qwen/Qwen3-8B`

## Limits

Arm 2 Step 40 beats 60-step 1-bit GRPO across all three RTL splits at lower token usage and preserves `95.0%` general non-regression against `92.5%` for Arm 1. On `fixed_eval`, `synth_clean` sits at `67.78%` vs `71.11%` at base and `protocol_fsm` remains at `0.0%` at Step 40, while Step 60 raises `fixed_eval` to `16.11% / 21.67%` and restores `synth_clean` to `71.11%` with slightly lower unseen `ood_family` pass@1 at `9.26%`.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
