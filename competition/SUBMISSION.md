# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

Base Ministral-3-14B passes `9.65%` (`33/342`) on our clean-room multi-turn Verilog-2001 RTL environment on the matched HF serving route (`11.70%` on the Hub mistral route), with `79.8%` (`91/114`) of eval tasks in the `0/3` dead-start regime. Under 1-bit GRPO, training `sampling/degenerate_group_frac` averages `0.6958` and Steps 1 to 9 are mostly `1.00`.

Turn-Causal Env-SDPG (`halo/trainers/grpo/environmental/loss/causal_sdpg.py`) rescues `0/G` groups with Verilator, Icarus Verilog, and Yosys hindsight bound to the edit turn that caused each error (`sdpg_gate_mode: zero_only`, `sdpg_feedback_scope: next_edit`, `sdpg_exclude_tools`, `sdpg_mask_control_tokens`). The user-turn boundary resolves to `[/INST]` on the Mistral tokenizer, and every Mistral control token (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `</s>`) is masked. Training degenerate fraction fell to `0.5917`.

## Result

1-variable preregistered ablation on identical 4x H100 hardware, seed `42`, 40 steps, and `train_clean_v3_324.jsonl`. Base and both merged trained arms were evaluated on the identical vLLM HF config route over seeds `101`, `202`, `303` (`max_turns=12`, `temperature=0.6`, `max_tokens=4096`). Paired tests use one-sided stratified sign-flip (`50k`) and task-clustered bootstrap (`20k`), reporting `max(p_boot, p_flip)` via `uv run --no-project --with numpy python3 competition/halo_rtl/scripts/paired_bootstrap.py <A> <B>`.

- All 342 episodes: base `9.65%` -> 1-bit GRPO `21.64%` -> Turn-Causal `25.73%`. Turn-Causal vs base `+16.08 pts [+10.23, +22.22]`, `W/T/L=35/73/6`, `p < 0.0001`. Turn-Causal vs 1-bit `+4.09 pts [-0.88, +9.06]`, `W/T/L=18/83/13`, `p = 0.0690`. Hub mistral-route base was `11.70%` (`+14.04 pts`, `p < 0.0001`).
- `fixed_eval`: base `10.56% / 21.67%` -> Turn-Causal `27.22% / 35.00%` (`p < 0.0001`), 1-bit `26.11% / 40.00%`.
- `ood_family` `dsp_pipe`: base `7.41%` -> Turn-Causal `22.22%` (`p = 0.0080`), 1-bit `14.81%`. Turn-Causal vs 1-bit is `+7.41 pts`, `p = 0.0617`.
- `fresh_ood_s9999`: base `11.11%` -> Turn-Causal `27.78%` (`p = 0.0277`), 1-bit `20.37%`.
- Preregistered fresh `set_q` (`120` out-of-range tasks, `360` eps): base `13.06%` -> 1-bit `20.00%` -> Turn-Causal `22.22%` (`+9.17 pts [+5.00, +13.62]`, `p < 0.0001` vs base, `+2.22 pts`, `p = 0.2131` vs 1-bit). `lint_clean` rose `27.8% -> 48.1%` and `synth_clean` rose `57.5% -> 70.6%`.
- General non-regression (`40` items): `80.0%` for base, 1-bit, and Turn-Causal. Zero-tool failures `0/342` for all three.
- Tokens per episode: base `69,839`, 1-bit `64,490`, Turn-Causal `58,312` (`-16.5%` vs base, `-9.6%` vs 1-bit). Completion tokens fell `6,838 -> 5,376`.

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_ministral3.sh competition/halo_rtl/configs/ministral3-14b-rtl-causal-sdpg-turn-causal.yaml train_clean_v3_324.jsonl ./outputs/ft-mistral
bash competition/halo_rtl/scripts/repro_eval_ministral3.sh valtteri-hashlist/halo-ministral-3-14b-causal-sdpg-rtl ./outputs/eval-ministral3 4096
```

Trained on 4x H100 80GB (`1` vLLM + `3` FSDP2 trainer ranks) in `294` minutes. For two-container eval, run `MERGE_ONLY=1` in `halo:hopper-1.3.0`, serve the merged directory on `:8000` in `halo:vllm-0.32.0-1.3.0` (`--config-format hf --tokenizer-mode mistral --limit-mm-per-prompt '{"image": 0}'`), install `verilator iverilog yosys`, and rerun `repro_eval_ministral3.sh`.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `mistralai/Ministral-3-14B-Instruct-2512-BF16`: `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`

## Limits

The lead over matched 1-bit GRPO is directional: `+4.09 pts` (`p = 0.0690`) on the standard eval and `+2.22 pts` (`p = 0.2131`) on fresh `set_q`. All primary arms share the vLLM HF config route, which applies no llama-4 query scale past position 16,384.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
