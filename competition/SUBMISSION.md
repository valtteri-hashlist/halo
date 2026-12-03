# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Best-use tracks: `nebius`, `white-circle`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

Base Ministral-3-14B passes `11.70%` (`40/342`) on our clean-room multi-turn Verilog-2001 RTL environment, with `77.2%` (`88/114`) of eval tasks in the `0/3` dead-start regime. Under 1-bit GRPO most prompt groups carry no reward variance (training `sampling/degenerate_group_frac` mean `0.6958`, Steps 1 to 9 mostly `1.00`).

Turn-Causal Env-SDPG (`halo/trainers/grpo/environmental/loss/causal_sdpg.py`) rescues `0/G` groups with Verilator, Icarus Verilog, and Yosys hindsight bound to the edit turn that caused each error (`sdpg_gate_mode: zero_only`, `sdpg_feedback_scope: next_edit`, `sdpg_exclude_tools`, `sdpg_mask_control_tokens`). The user-turn boundary resolves to `[/INST]` on the Mistral tokenizer, and every Mistral control token (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `</s>`) is masked. Degenerate fraction fell to `0.5917`.

## Result

1-variable preregistered ablation (`scratch/rl/prereg/ministral3_ablation_v1/prereg.md`) on identical 4x H100 hardware, seed `42`, 40 steps, `train_clean_v3_324.jsonl`, evaluated over seeds `101`, `202`, `303` (`max_turns=12`, `temperature=0.6`, `max_tokens=4096`). Paired tests: one-sided stratified sign-flip (`50k`) and task-clustered bootstrap (`20k`), reporting `max(p_boot, p_flip)` via `uv run --no-project --with numpy python3 scratch/rl/paired_bootstrap.py <A> <B>`.

- All 342 episodes: base `11.70%` -> 1-bit GRPO `21.64%` -> Turn-Causal `25.73%`. Turn-Causal vs base `+14.04 pts [+8.77, +19.59]`, `W/T/L=31/79/4`, `p < 0.0001`. Turn-Causal vs 1-bit `+4.09 pts [-0.88, +9.06]`, `W/T/L=18/83/13`, `p = 0.0690`
- `fixed_eval` (60 tasks): `12.78% / 23.33%` -> `27.22% / 35.00%` (`p = 0.0005` vs base), 1-bit `26.11% / 40.00%`
- `ood_family` `dsp_pipe` (36 unseen tasks): `7.41%` -> `22.22%` (`W/T/L=9/27/0`, `p = 0.0016` vs base), 1-bit `14.81%` (Turn-Causal vs 1-bit `+7.41 pts`, `p = 0.0617`)
- `fresh_ood_s9999` (18 tasks): `16.67%` -> `27.78%` (`p = 0.1257`), 1-bit `20.37%`
- Preregistered fresh `set_q` (120 out-of-range tasks, 360 eps): base `13.33%` -> 1-bit `20.00%` -> Turn-Causal `22.22%` (`+8.89 pts [+4.44, +13.61]`, `p = 0.0001` vs base, `+2.22 pts`, `p = 0.2131` vs 1-bit), `lint_clean` `24.2% -> 48.1%`, `synth_clean` `61.4% -> 70.6%`
- General non-regression (40 items): `80.0%` for base, 1-bit, and Turn-Causal. Zero-tool failures `0/342` for all three
- Tokens per episode: base `69,901`, 1-bit `64,490`, Turn-Causal `58,312` (`-16.6%` vs base, `-9.6%` vs 1-bit). Completion tokens `6,939 -> 5,376`

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_train_ministral3.sh competition/halo_rtl/configs/ministral3-14b-rtl-causal-sdpg-turn-causal.yaml train_clean_v3_324.jsonl ./outputs/ft-mistral
bash competition/halo_rtl/scripts/repro_eval_ministral3.sh valtteri-hashlist/halo-ministral-3-14b-causal-sdpg-rtl ./outputs/eval-ministral3 4096
```

Trained on 4x H100 80GB (1 vLLM + 3 FSDP2 trainer ranks) in 294 minutes.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `mistralai/Ministral-3-14B-Instruct-2512-BF16`: `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`

## Limits

The lead over matched 1-bit GRPO is directional: `+4.09 pts` (`p = 0.0690`) on the standard eval and `+2.22 pts` (`p = 0.2131`) on fresh `set_q`. Base was served from the Hub release (`--config-format mistral`), while both merged trained arms were served from a Halo export on the HF config route, where vLLM applies no llama-4 query scale past position 16,384. The two trained arms share one route, while comparisons against base cross routes.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
