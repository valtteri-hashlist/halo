# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: `modal`, `nebius`, `baseten`, `white-circle`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

We built a clean-room Apache-2.0 multi-turn Verilog-2001 RTL environment (`competition/halo_rtl`) verified by Verilator, Icarus Verilog, and Yosys, and trained `unsloth/gpt-oss-20b-BF16` with Halo environmental GRPO. Base `gpt-oss-20b` passes `37.13%` (`127/342`) with `42.1%` (`48/114`) `0/3` dead-start eval tasks and `0.425` training `sampling/degenerate_group_frac`, so pure on-policy 1-bit GRPO (`use_env_sdpg: false`) has ample reward variance.

We also implemented Causal Env-SDPG (`halo/trainers/grpo/environmental/loss/causal_sdpg.py`) and ran a controlled ablation on identical compute, seed, and data. Because Causal Env-SDPG trails 1-bit GRPO on `gpt-oss-20b`, we ship 1-bit GRPO Step 60 (`valtteri-hashlist/halo-gpt-oss-20b-grpo-1bit-rtl`) and report Causal Env-SDPG as a negative ablation. Those B200 runs still uncovered two hindsight bugs fixed in `causal_sdpg.py`: user-turn splicing removes a token-0 KL spike, and `sdpg_exclude_tools` plus `sdpg_mask_control_tokens` reverses epistemic hindsight collapse (`29.4% -> 51.1%` `fixed_eval` at Step 20).

## Result

Trained `unsloth/gpt-oss-20b-BF16` LoRA `r=64` for 60 steps on 4x B200 (seed `42`, `train_clean_114.jsonl`, zero eval overlap) and evaluated across seeds `101`, `202`, `303` (`max_turns=12`, `temperature=0.6`, `max_tokens=8192`). Paired tests use one-sided stratified sign-flip (`50k`) and task-clustered bootstrap (`20k`), reporting `max(p_boot, p_flip)` via `uv run --no-project --with numpy python3 competition/halo_rtl/scripts/paired_bootstrap.py <base_dir> <trained_dir>`.

- All 342 episodes (114 tasks): `37.13% -> 51.46%` (`+14.33 pts`, 95% CI `[+8.77, +19.88]`, `W/T/L=47/56/11`, `p < 0.0001`)
- `fixed_eval` (60 tasks): pass@1 `50.6% -> 61.7%` (`+11.11 pts`, `p = 0.0029`), pass@3 `73.3% -> 80.0%`, `lint_clean` `78.9% -> 87.8%`, `synth_clean` `93.3% -> 91.7%`
- `ood_family` `dsp_pipe` (36 tasks): pass@1 `13.0% -> 31.5%` (`+18.52 pts`, `p = 0.0035`), pass@3 `30.6% -> 52.8%`, `lint_clean` `62.0% -> 75.9%`, `synth_clean` `86.1% -> 88.9%`
- `fresh_ood_s9999` (18 tasks): pass@1 `40.7% -> 57.4%` (`+16.67 pts`, `p = 0.0076`), pass@3 `61.1% -> 66.7%`, `lint_clean` `70.4% -> 81.5%`, `synth_clean` `96.3% -> 92.6%`
- General non-regression (40 items): `97.5% -> 97.5%`. Zero-tool failures: `18.4% -> 0.0%` (`63/342 -> 0/342`)
- Token profile (all-342): total tokens rose `32,309.7 -> 44,180.8` (`+36.7%`, `fixed_eval` `29,491.6 -> 38,164.8`) as tool calls rose `5.49 -> 8.30`, while completion tokens fell `12,172.2 -> 10,872.9` (`-10.7%`)
- Causal Env-SDPG negative ablations: unmasked `v2` Step 20 `22.81%`, masked `v3` Step 60 `45.03%` (`62.2%` fixed, `13.0%` `dsp_pipe`, `51.8%` fresh, `-6.43 pts` vs Arm 1 `p = 0.9971`, `-18.52 pts` on `dsp_pipe` `p = 1.0000`), `v4` `zero_only` Step 20 `45.03%` (`26.9%` `dsp_pipe`, `-6.43 pts` `p = 0.9922`), Arm 3 `v4` Step 60 `med` `42.11%`

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train.sh competition/halo_rtl/configs/gptoss-20b-rtl-grpo-1bit.yaml train_clean_114.jsonl ./outputs/ft-gpt-oss
bash competition/halo_rtl/scripts/repro_eval.sh valtteri-hashlist/halo-gpt-oss-20b-grpo-1bit-rtl ./outputs/eval-rtl
```

Requires 4x B200 GPUs (1 vLLM + 3 ZeRO-2 trainer ranks). Trains in 263 minutes.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `unsloth/gpt-oss-20b-BF16`: `https://huggingface.co/unsloth/gpt-oss-20b-BF16`

## Limits

Total episode tokens rise `36.7%` (`32,309.7 -> 44,180.8`) because tool calls grow from `5.49` to `8.30`, expanding multi-turn prompt context even as completion tokens drop `10.7%` (`12,172.2 -> 10,872.9`). Synthesis-clean dips slightly on `fixed_eval` (`93.3% -> 91.7%`) and `fresh_ood_s9999` (`96.3% -> 92.6%`). Causal Env-SDPG trails 1-bit GRPO (`-6.43 pts` overall, `-18.52 pts` on `dsp_pipe`), showing hindsight distillation hurts when base dead-start share is low (`42.1%`).

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
