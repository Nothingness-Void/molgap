# DeMol-CIN width capacity at 500K

Does increasing the atom/bond/ring/virtual widths from 144/112/112/144 to 192/144/144/192 improve fixed-endpoint 500K development accuracy? The [prior DropPath pair](../pcqm_demol_droppath_fast_500k_20261127/decision.md) measured 98.032 meV pass-60 MAE and 0.604 meV give-back for the control configuration. The 100K depth-increasing DropPath study varied the stochastic-depth schedule at fixed block count. This screen tests architectural capacity.

The same-run reference is eight layers with atom/bond/ring/virtual widths 144/112/112/144. The candidate uses 8 layers, widths 192/144/144/192. Both use uniform per-molecule residual DropPath 0.10, at most 16 chordless rings of size at most 8, cached batch context and compact CSR features.

Both workers run on separate T4s in FP32 with TF32 disabled. Each uses seed 42, batch 512 with drop-last, 976 updates per pass and 58,560 updates over 60 passes (29,982,720 presentations). Use AdamW at 0.002, weight decay 0.05, gradient clip 1.0, four-pass warmup, cosine decay to 1e-6 and primary EMA 0.996006. Build shared cellular features once and retain both splits in VRAM. Score every development row each pass using EMA. Mount `nothingnessvoid/pcqm4mv2-ogb-fixed-500k-scnet-v1` read-only. Train uses rows 0–499,999 and internal development uses rows 500,000–549,999. Tail holdout, official validation and test roles are outside this experiment.

## Decision

Nominate for seed replication if pass-60 primary EMA MAE improves by at least 2.5 meV, the paired 95% upper bound is below zero, and candidate give-back is at most 1.0 meV. Use 2,000 paired bootstrap draws on aligned internal-development rows at pass 60. Give-back is pass-60 minus best primary-EMA MAE. Record best EMA and native process-wall cost separately. If either pass-60 endpoint or its aligned predictions are missing, the fixed-endpoint screen is inconclusive. Retain the eight-layer control when the candidate misses the scientific gate.

## Resource decision

The first authorized T4x2 session is capped at 9.5 hours. Retain atomic checkpoints and pause ahead of the session deadline. Continue from the retained model, optimizer, sampler cursor, RNG and EMA state. Native repeatability qualification runs before formal training, which uses nondeterministic FP32 CUDA kernels.
