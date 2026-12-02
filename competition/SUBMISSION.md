# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: `modal`, `nebius`, `baseten`
- Team lead: `@valtteri-hashlist`
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

Standard 1-bit scalar RLVR drops `0/G` dead-start prompt groups and gives uniform credit across multi-turn reasoning and tool calls. We added Causal Env-SDPG to Halo's environmental GRPO trainer in `halo/trainers/grpo/environmental/loss/causal_sdpg.py` with a clean-room Apache-2.0 Verilog-2001 RTL environment verified by Verilator, Icarus Verilog, and Yosys.

Live B200 runs exposed two multi-turn hindsight failure modes. First, appending hindsight after the assistant header caused a token-0 KL spike. Splicing hindsight before the user-turn boundary fixed it. Second, feeding future verifier outputs into a hindsight teacher penalized verification tools and `<|end|>` thinking-close tokens, dropping unmasked Step 20 `fixed_eval` pass@1 from `50.6%` to `29.4%`. Action-class causal masking via `sdpg_exclude_tools` and control-token masking via `sdpg_mask_control_tokens` reversed that drop, raising Step 20 `fixed_eval` pass@1 to `51.1%` and cutting zero-tool failures from `18.4%` at base to `0.9%` at Step 60.

## Result

On `unsloth/gpt-oss-20b-BF16` LoRA `r=64` trained for 60 steps on 4x B200 with seed `42` across 114 audited clean-room RTL tasks and evaluated over 3 seeds `101`, `202`, `303` with `max_turns=12`, `temperature=0.6`, and `max_tokens=8192`, `fixed_eval` pass@1 rose from `50.6%` to `62.2%`.

- `fixed_eval`: pass@1 `50.6% -> 62.2%`, pass@3 `73.3% -> 80.0%`, `lint_clean` `75.0% -> 84.4%`, `synth_clean` `91.1% -> 93.3%`
- `fixed_eval` `protocol_fsm` dead-start family: pass@1 `5.6% -> 8.3%`, pass@3 `16.7% -> 25.0%`
- `ood_family` `dsp_pipe` unseen family: pass@1 `13.0% -> 13.0%`, pass@3 `30.6% -> 33.3%`
- `fresh_ood_s9999` fresh generator split: pass@1 `40.7% -> 51.8%`, pass@3 `61.1% -> 66.7%`, `protocol_fsm` `0.0% -> 11.1%`, `lint_clean` `72.2% -> 85.2%`, `synth_clean` `88.9% -> 94.4%`
- General non-regression across 40 math, knowledge, instruction-following, and tool-use items: `97.5% -> 97.5%`
- Zero-tool failure rate across all 342 eval episodes: `18.4% -> 0.9%`
- `fixed_eval` average tokens per episode: `29,491.6 -> 43,068.2`
- Controlled 60-step 1-bit GRPO baseline: `61.7%` `fixed_eval`, `31.5%` `ood_family`, `57.4%` `fresh_ood_s9999`

## How to reproduce

```bash
bash -lc 'apt-get update && apt-get install -y verilator iverilog yosys && torchrun --nproc_per_node=3 competition/halo_rtl/train_rtl.py competition/halo_rtl/configs/gptoss-20b-rtl-causal-sdpg.yaml --report_to=none'
```

Requires 4x B200 GPUs with 1 vLLM rollout server and 3 ZeRO-2 trainer ranks. Runs in 284 minutes.

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `unsloth/gpt-oss-20b-BF16`: `https://huggingface.co/unsloth/gpt-oss-20b-BF16`

## Limits

Gating Causal Env-SDPG with `zero_or_failed` keeps reverse-KL active on failed rollouts inside mixed groups through Step 60. That raises `fixed_eval` to `62.2%` against `61.7%` for 1-bit GRPO, lifts `synth_clean` to `93.3%` and `94.4%`, and breaks `protocol_fsm`. It trails 1-bit GRPO on the unseen `dsp_pipe` family at `13.0%` vs `31.5%`, and raises episode token count from `29,491.6` to `43,068.2`. Our `zero_only` gate mode targets `0/G` dead-start groups so mixed groups stay on on-policy GRPO.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
