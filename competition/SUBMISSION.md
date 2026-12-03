# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

Base `Qwen/Qwen3-8B` with `enable_thinking: false` passes `6.14%` of episodes across 342 runs on multi-turn Verilog-2001 RTL design. Under standard 1-bit scalar GRPO, most training prompt groups have zero reward variance and get dropped. Training then narrows onto a small subset of tasks and drops `fixed_eval` pass@3 from `18.33%` down to `13.33%` at Step 60.

We added Turn-Causal Env-SDPG to Halo in `halo/trainers/grpo/environmental/loss/causal_sdpg.py` with our clean-room Apache-2.0 RTL environment verified by Verilator, Icarus Verilog, and Yosys. It combines user-turn boundary hindsight splicing, `sdpg_exclude_tools` to keep hindsight off verification tools, `sdpg_mask_control_tokens` to protect `<think>` and `<tool_call>` delimiters, `sdpg_gate_mode: zero_only` for dead-start-only gating, and `sdpg_feedback_scope: next_edit` for turn-level causal credit attribution.

## Result

We trained `Qwen/Qwen3-8B` LoRA `r=64` with seed `42` on 114 audited clean-room RTL tasks in `train_clean_114.jsonl` with zero eval overlap, and scored all arms over 3 seeds `101`, `202`, and `303` with `enable_thinking=false`, `max_turns=12`, `temperature=0.6`, and `max_tokens=4096`. At Step 40, Turn-Causal Env-SDPG beat a 60-step 1-variable 1-bit GRPO control across the main splits and general non-regression.

- All 342 episodes: `6.14% -> 10.82%`
- `fixed_eval`: Base `8.89% / 18.33%` -> Arm 2 Step 40 `12.22% / 20.00%` vs Arm 1 Step 60 `11.11% / 13.33%`, `lint_clean` `32.22% -> 47.22%`, `skid_pipe` `11.11% / 25.00% -> 27.78% / 41.67%`
- `ood_family` `dsp_pipe`: Base `3.70% / 5.56%` -> Arm 2 Step 40 `11.11% / 16.67%` vs Arm 1 Step 60 `10.19% / 19.44%`, `lint_clean` `37.04% -> 47.22%`, `synth_clean` `71.30% -> 75.93%`, tokens `49,298.2 -> 48,482.5`
- `fresh_ood_s9999`: Base `1.85% / 5.56%` -> Arm 2 Step 40 `5.56% / 5.56%` vs Arm 1 Step 60 `11.11% / 11.11%`
- General non-regression across 40 items: Base `95.0%` -> Arm 2 Step 40 `97.5%` vs Arm 1 Step 60 `92.5%`
- Blind Nebius A/B with `openai/gpt-oss-120b`: Step 40 vs Base `15W/3L/12T` and vs Arm 1 Step 60 `13W/7L/10T` with `synthesizability` `3.37 -> 3.90`
- White Circle 6-policy anti-Goodhart audit: `0` passed-and-flagged passes

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_qwen3.sh competition/halo_rtl/configs/qwen3-8b-rtl-causal-sdpg-turn-causal.yaml train_clean_114.jsonl ./outputs/ft-hf
```

Evaluate with:

```bash
bash competition/halo_rtl/scripts/repro_eval_qwen3.sh valtteri-hashlist/halo-qwen3-8b-causal-sdpg-rtl ./outputs/eval-qwen3 false 4096
```

Trained on 4x A100 80GB GPUs with 1 vLLM server and 3 FSDP2 trainer ranks in 336 minutes to `checkpoint-40`.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `Qwen/Qwen3-8B`: `https://huggingface.co/Qwen/Qwen3-8B`

## Limits

Arm 2 Step 40 beats 60-step 1-bit GRPO on `fixed_eval` pass@1 at `12.22%` vs `11.11%`, `fixed_eval` pass@3 at `20.00%` vs `13.33%`, unseen `ood_family` pass@1 at `11.11%` vs `10.19%`, `lint_clean`, tokens, and `general_nonregression` at `97.5%` vs `92.5%`. It trails Arm 1 on the 18-task `fresh_ood_s9999` split at `5.56%` vs `11.11%` and stays at `0.0%` on `protocol_fsm`. The 8-hour Vertex wall clock ended the A100 job at Step 56/60 after committing `checkpoint-20` and `checkpoint-40`.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
