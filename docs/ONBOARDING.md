# Onboarding

A short map for an agent's first hour. It owns pitfalls and orientation only; `AGENTS.md` owns
the hard rules, `ARCHITECTURE.md` the code owners, `CURRENT_STATE.md` the status. Every line
below was checked against a file or a command run on this machine.

## What the project is

MolGap predicts HOMO, LUMO and gap (eV) under PubChemQC B3LYP contracts. Two tracks:
Track A ships a pure-2D model (`src/molgap/inference.py`); Track B pushes PCQM4Mv2 gap
accuracy (`CURRENT_STATE.md`, "Track B"). The best Track B models are two-stage and use
only 2D input at inference.

## The Track B model family

| Part | What it is | Code or record |
|---|---|---|
| Backbone | GPTrans-T with the true-bond residual addon and `pair_update_norm` (about 5.87M parameters) | `src/molgap/gptrans.py`, `gptrans_bond_local.py`, `gptrans_bond_pair_norm.py` |
| Stage 1 (M1) | Predicts a 64-bin distance distribution from 2D | `experiments/pcqm_tgt_neural_dist_500k_20261204/` |
| Stage 2/3 (M2, M3, C1, D3) | Stage 2 feeds noisy-DFT distances; Stage 3 trains against frozen M1 (M3 samples, C1 uses expected-RBF input); D3 puts a DeMol back half on the same recipe | `experiments/pcqm_tgt_*_500k_*/decision.md` |
| DeMol | Sparse cellular-complex network, no attention | `src/molgap/demol_cin.py` |

The staged idea and the locally smoothed 3D noise formula come from TGT
(`protocol.md` of the neural-dist experiment cites "TGT §3.2 Eq. 7"). The backbone, the
heads and the training code are this project's own. Do not call the backbone TGT.

For closed and open questions per family read `research_memory/derived/families.md` before
proposing work. A closed negative releases no retry and no scale-up.

## Where to start

| You want to | Read |
|---|---|
| Change code | `ARCHITECTURE.md` (which file owns it) |
| Submit, retrieve, close a run | `docs/operations/LIFECYCLE_MAP.md`, then the platform skill under `skills/` |
| Know what is true now | `CURRENT_STATE.md`, then the family page |
| Find an old result | `experiments/<name>/decision.md`; weights are not always local |

Run local CLIs through `platforms/local/run.py`. Use `.venv\Scripts\python.exe`; a bare
`python` or `python3` is the system Python 3.10 without torch.

## Pitfalls on this Windows machine

- **Hiding the GPU:** `CUDA_VISIBLE_DEVICES=""` does not hide it here (`torch.cuda.is_available()` stays `True`). Use `-1`, set before torch is imported (`os.environ` in the script, or the shell variable).
- **One 8 GB GPU and the CPU/RAM budget are shared by all sessions.** Run `platforms/local/gpu_status.py` first (jobs, scheduler queue, progress, stuck-waiter alarm). Queue every run with `platforms/local/local_sched.py submit --label X [--gpu] [--cpus N] [--ram-gb G] -- <command>` (`--help` lists the rest): jobs start by priority then shortest first (give `--est-min`; short ones fill gaps), survive your session, and `local_sched.py wait ID` blocks until one ends. `gpu_lock.py run` still works and shares the same card lock. Windows shows no per-process memory (`N/A`), so the card is judged by total use and by command line. Two jobs at once each run about 1.8 times slower, and a third can run out of memory.
- **File times lag** for files a running job holds open. Judge a job alive by its process and the line count of its `train_log.jsonl`, not by modified time.
- **Git Bash** breaks `tar` on `C:` paths; run such tools from PowerShell.
- **Non-ASCII checkout path:** keep the ASCII junction described in `AGENTS.md`; run in-process Python, not a launcher stub, when a tool fails on the path.
- **Local training:** keep `training_workers` at 0 and set a VRAM and RAM watchdog; `spawn` handle growth has frozen the machine before.
- **Open-file moves:** never move or delete a checkpoint a live process may write (`last_checkpoint.pt` is rewritten every pass).

## Disk

Retention rules are in `docs/operations/LOCAL_STORAGE_RETIREMENT.md`. Use
`platforms/local/reclaim_storage.py` (dry run by default). Do not hardlink-dedupe. Keep the
custody folders named there. Before moving a folder off the disk, check that no `decision.md`,
RML record or live worktree points at a file inside it.

## Cost of a local test (RTX 5060)

C1 (frozen M1 plus M3) takes about 120 s train plus 14 s dev eval per 250K-row pass at batch 256;
the front fold takes about 80 s per pass. Dev eval can run every N passes without changing
weights (`experiments/pcqm_stage1_speedup_20261212/`, on branch
`codex/exp/pcqm-ceiling-speedup-20261212`). TF32 and bf16 are faster but change results.
