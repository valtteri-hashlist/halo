# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

At 8B scale on multi-turn Verilog-2001 RTL design, base `Qwen/Qwen3-8B` in default thinking mode hits the 8192-token limit before issuing a tool call on `85.38%` of episodes. Disabling thinking mode via `enable_thinking: false` drops zero-tool failures to `7.02%` and places the base model at `6.14%` overall pass@1, or `21/342` episodes. Under standard 1-bit scalar GRPO at this pass rate, `67%` to `100%` of training prompt groups become degenerate. Training then over-concentrates on a narrow subset of tasks and drops `fixed_eval` pass@3 from `18.33%` at base down to `13.33%` at Step 60.

We added Turn-Causal Env-SDPG to Halo's environmental GRPO trainer in `halo/trainers/grpo/environmental/loss/causal_sdpg.py` on top of our clean-room Apache-2.0 RTL environment verified by Verilator, Icarus Verilog, and Yosys. Five mechanisms work together. First, user-turn boundary splicing keeps hindsight off the assistant header. Second, action-class causal masking via `sdpg_exclude_tools` keeps hindsight gradients off verification tools. Third, control-token masking via `sdpg_mask_control_tokens` protects `<think>` and `<tool_call>` delimiters. Fourth, dead-start-only gating via `sdpg_gate_mode: zero_only` leaves mixed groups on on-policy GRPO. Fifth, turn-level causal attribution via `sdpg_feedback_scope: next_edit` scopes each EDA diagnostic strictly to the edit turn that caused it.

## Result

We trained `Qwen/Qwen3-8B` LoRA `r=64` with seed `42` on 114 audited clean-room RTL tasks in `train_clean_114.jsonl` with zero overlap against eval splits. All arms were evaluated over 3 seeds `101`, `202`, and `303` with `enable_thinking=false`, `max_turns=12`, `temperature=0.6`, and `max_tokens=4096`. At Step 40, Turn-Causal Env-SDPG raised `fixed_eval` pass@1 from `8.89%` to `12.22%` and beat a 60-step 1-variable 1-bit GRPO control across the main splits and general non-regression.

- All 342 episodes: `21/342` or `6.14%` -> `37/342` or `10.82%`, a `+76.2%` relative gain
- `fixed_eval`, 60 tasks and 180 eps: Base `8.89% / 18.33%` -> Arm 2 Step 40 `12.22% / 20.00%` against Arm 1 Step 60 `11.11% / 13.33%`, `lint_clean` `32.22% -> 47.22%`, `skid_pipe` `11.11% / 25.00% -> 27.78% / 41.67%`
- `ood_family` `dsp_pipe`, 36 unseen tasks and 108 eps: Base `3.70% / 5.56%` -> Arm 2 Step 40 `11.11% / 16.67%` against Arm 1 Step 60 `10.19% / 19.44%`, `lint_clean` `37.04% -> 47.22%`, `synth_clean` `71.30% -> 75.93%`, tokens `49,298.2 -> 48,482.5`
- `fresh_ood_s9999`, 18 fresh tasks and 54 eps: Base `1.85% / 5.56%` -> Arm 2 Step 40 `5.56% / 5.56%` against Arm 1 Step 60 `11.11% / 11.11%`
- General non-regression across 40 math, knowledge, instruction-following, and tool-use items: Base `95.0%` -> Arm 2 Step 40 `97.5%` against Arm 1 Step 60 `92.5%`
- Blind Nebius A/B judging with `openai/gpt-oss-120b` over 30 stratified pairs: Step 40 vs Base `15W / 3L / 12T` with `code_quality` `2.43 -> 3.00` and `synthesizability` `3.40 -> 3.87`, and Step 40 vs Arm 1 Step 60 `13W / 7L / 10T` with `synthesizability` `3.37 -> 3.90`
- Live White Circle 6-policy anti-Goodhart audit: `0` passed-and-flagged trajectories across audited episodes

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_qwen3.sh competition/halo_rtl/configs/qwen3-8b-rtl-causal-sdpg-turn-causal.yaml train_clean_114.jsonl ./outputs/ft-hf
```

Evaluate the resulting adapter with:

```bash
bash competition/halo_rtl/scripts/repro_eval_qwen3.sh valtteri-hashlist/halo-qwen3-8b-causal-sdpg-rtl ./outputs/eval-qwen3 false 4096
```

Trained on 4x A100 80GB GPUs with 1 vLLM rollout server and 3 FSDP2 trainer ranks in 336 minutes to `checkpoint-40`.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `Qwen/Qwen3-8B`: `https://huggingface.co/Qwen/Qwen3-8B`

## Limits

Turn-Causal Env-SDPG at Step 40 beats 60-step 1-bit GRPO on `fixed_eval` pass@1 at `12.22%` vs `11.11%`, `fixed_eval` pass@3 at `20.00%` vs `13.33%`, unseen `ood_family` pass@1 at `11.11%` vs `10.19%`, `lint_clean`, episode token count, and `general_nonregression` at `97.5%` vs `92.5%`. It trails 1-bit GRPO on the smaller 18-task `fresh_ood_s9999` split at `5.56%` vs `11.11%` and stays at `0.0%` on `protocol_fsm` at 8B scale. The 8-hour Vertex wall clock ended the A100 training job at Step 56/60 after committing verified `checkpoint-20` and `checkpoint-40`.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-03
