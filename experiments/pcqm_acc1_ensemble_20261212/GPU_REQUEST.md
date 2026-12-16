# ACC-1 GPU request

Ask: one GPU run, about 20 min wall (estimate), under 2 GB VRAM expected (script limit 6 GB).
Why: 20 members x 2 row sets x 50,000 rows of pure-2D inference, no training. The CPU smoke matched the recorded numbers.
## Prerequisites
- GPU is free (speed run finished): `nvidia-smi` shows no other compute process.
- User approves official train rows [600000,650000) as selection rows (DESIGN.md, Data and approval).
- Unset the CPU-only variable: `Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue`.
## Commands (PowerShell)
```
cd D:\molgap-worktrees\acc1-20261212\experiments\pcqm_acc1_ensemble_20261212
D:\文档\molgap\.venv\Scripts\python.exe predict_members.py --members members.json --only all --rows both --device cuda --check-dev --batch 256 --max-vram-gb 6 --min-free-ram-gb 4
D:\文档\molgap\.venv\Scripts\python.exe select_and_score.py
```
Output (about 35 MB): D:\molgap-artifacts\acc1-ensemble-20261212\ (preds\, checks.json, selection.json, result.json).
The first command is resumable: after any stop, run it again; finished members are skipped.
## Time estimate
Member-cost units from the CPU smoke (C1 member = 1; U1 2.8, S3 1.4 each, A1-M2 1.9, D3 0.85 each): 23.1 units x 100,000 rows x
0.316 ms = 12 min (anchor: RTX 5060, K=1, batch 256, estimate) + about 3 min for family subprocess start, load and D3 cell build
(6 family members x 2 row sets) = about 15-20 min. Sanity line: CPU smoke (6 threads) took 0.7-2.4 s per 256 rows per member,
so a CPU-only full run is about 2.2 h; the GPU run should be about 8x faster. The cuda path is untested (no GPU used so far).
Order and abort: soup@fine and c1@fine run first, dev first. If either fails the full-dev check the script stops (exit 3) by itself.
TF32: matmul full fp32 (as c1_eval.py / c1_soup.py, which set no flag); D3 sets cudnn TF32 off (its engine.preflight); sub20m has no flag.
## If a check fails
- `checks.json` lists each member. A member that fails (|delta dev MAE| > 0.05 meV vs the recorded file) is dropped from the
  pool by select_and_score.py automatically (rule step 1). Do not change the tolerance.
- If c1@fine or soup@fine fails the full-dev check the run aborts by itself (exit 3). soup@fine is the reference of the verdict: find the
  cause (GPU numerics, batching, wrong front) before any rerun. The 256-row CPU check of both passed (delta below 0.002 meV).
- If it stops for VRAM or RAM it prints why. A lower --batch pads differently, so re-check.
- Do not run select_and_score.py twice to "try again": step 4 refuses a second run without --force-rescore.
