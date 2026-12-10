# Submission

## Track

- Track: unjudged code-reference branch (`track: ""`, `final_review: false` in `competition/submission.yaml`)
- Model: `Qwen/Qwen3-8B`
- Best-use tracks: none
- Team lead: @valtteri-hashlist
- Branch of the public fork that holds the final code: `ft-sampler-replay`

## What changed and why

This branch holds the clean-room coupled Final-Hidden-State Sampler Replay implementation and `halo_rtl` training configuration (`competition/halo_rtl/configs/qwen3-8b-rtl-sampler-replay-final.yaml`) referenced by our technical writeup. Coupled Sampler Replay restores the student trainer's exact sampled hidden states across replay turns on all-fail groups. We publish this branch as reproducible code reference alongside our judged `ft-hf` track (`Qwen/Qwen3-8B` Turn-Causal Env-SDPG).

## Result

Unjudged code-reference branch. Judged `ft-hf` submission metrics live on branch `ft-hf`.

## How to reproduce

```bash
bash competition/halo_rtl/scripts/repro_sampler_replay_qwen3.sh competition/halo_rtl/configs/qwen3-8b-rtl-sampler-replay-final.yaml train_clean_114.jsonl ./outputs/ft-sampler-replay 42
```

## What it builds on

- Halo: `https://github.com/whitecircle/halo`
- `Qwen/Qwen3-8B`: `https://huggingface.co/Qwen/Qwen3-8B`
- Sampler Replay (`arXiv:2611.41862`): `https://arxiv.org/abs/2611.41862`

## Limits

Published strictly as a code-reference branch (`track: ""`, `final_review: false`), not as a ranked submission.

## Acknowledgment

- Rules read and accepted by: @valtteri-hashlist, 2026-12-01
