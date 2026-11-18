# CutlassGT vs GPTrans-T on one RTX 5060

User-authorized local follow-up, 2026-11-19 JST, as delegated from Codex
thread 01a0d718-4048-7b73-8d91-679369adc752. Run CutlassGT first and
GPTrans-T second in separate processes. Stop by 08:30 JST, retaining
resumable state. No remote launch.

Use the original CutlassGT fixed 100K contract: seed 42, FP32, TF32 off,
batch 128, AdamW, 4-pass warmup and 60-pass cosine, selected EMA .999 and
auxiliary EMA .9999. Both local runs use Torch 2.7.1+cu128. Only rows
0-99999 (train) and 100000-149999 (internal development) may be read.
Official valid, tail and test are excluded.

The candidate uses the exact shuffled topology preparation from 58038400b.
The reference uses GPTrans-T BondLocal with fresh pair-update normalization.
Assess selected development MAE (candidate minus reference <= -3 meV and
upper paired 95% bootstrap bound < 0) and measured end-to-end throughput.
Record incomplete results only at matched exposure. No scale-up follows
automatically.
