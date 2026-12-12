# Brief: C1 speed, CPU-only design and code (12-12)

User decision (verbatim intent): speed first, so more experiments fit in the same time. Take over speed work while the "training speedup" session is disconnected. Work on your own branch; do not edit files on branch codex/exp/pcqm-ceiling-speedup-20261212 or its worktree D:/molgap-worktrees/speedup-20261212 (read only). New experiment and new architecture ideas are parked.

Worktree: D:/molgap-worktrees/c1-graph-20261212, branch codex/exp/pcqm-c1-static-graph-20261212 (cut from speedup tip 935555d5c, so its code is here). Put ALL new work in experiments/pcqm_c1_graph_speed_20261212/ . Do not edit shared trainers, verifiers, tests, .gitattributes. Do not push.

## Hard limits
- NO GPU. CPU only: set CUDA_VISIBLE_DEVICES=-1 (an empty string does NOT hide the GPU on Windows). The card is full (mirror fold + electronic-aux jobs, ~1.3 GB free). If a GPU measurement is needed, STOP and write a request: what, how long (minutes), how much VRAM, which gate it decides. The user approves.
- Python: .venv\Scripts\python.exe of the primary checkout (D:/文档/molgap/.venv), run via platforms/local/run.py from the worktree.
- Tail holdout (training rows 3,250,000..3,378,605) never used. Official valid report-only. Some docs (CURRENT_STATE.md, decision files) contain tail numbers: ignore them.
- Pure 2D inference, no external data. 50 GB new-space cap. No IMS/Colab. No other session's files/processes.
- Testing rule (AGENTS.md): do not let test code growth exceed feature code growth; reuse existing tests (test_cache_cpu.py, test_padded_cpu.py); one real-flow CPU check beats many stub tests.
- Reports: short words, active voice, English docs.

## What is already known (read these first; do not repeat)
- D:/molgap-artifacts/status_20261212_evening.md section 1 (window results, 25,600 rows, shared-GPU caveat) and D:/molgap-artifacts/gpu_queue/speed_handoff_notes.md.
- Done and bit-identical (deterministic mode): static per-batch input cache (fast_cache.py; C1 -4..-6%, front -0..-4%), eval every N passes (C1 -13.7 s per skipped pass, ~6.7% of a 40-pass chain).
- Front whole-step CUDA graph with padded static shapes (padded.py FrontGraphStep): -13% (-17% det), enqueue 50 -> 3.5 ms per step, but weights differ from eager (max diff 0.019 vs noise floor 0.004; not bit-identical, equivalence unresolved). 26 eager steps in the run, reason undocumented.
- TF32 (C1 -25%, front -18%) and bf16 (C1 -20%) change results (+0.12..+1.0 meV dev within 4 passes); not adopted.
- C1 step: ~125 ms enqueue ~= step time, ~2996 kernels, ~3 host syncs (pair_index nonzero etc.). C1 whole-step graph NOT built. Front graph made enqueue 3.5 ms but wall only -13%, so the front is mostly GPU-bound at ~72 ms/step; whether C1 is launch-bound or GPU-bound is UNKNOWN (GPU was shared).
- Prior Opus design: experiments/pcqm_new_arch_design_20261212/DESIGN_speed_opus.md (on branch codex/exp/pcqm-new-arch-design-20261212, D:/molgap-worktrees/new-arch-20261212/...). Its audit and CPU facts: pad fill 0.9995, mean 13.92 / max 20 heavy atoms.

## Tasks
1. Decide the cheapest set of speed levers that keep the SAME result: (a) apply eval-every-N to the real chain, (b) C1 whole-step graph on padded static shapes, (c) fix why the front graph is "approximately equal", not bit-identical (padding order? atomics? eager steps?), (d) remove C1 host syncs (precompute pair_index / SPD per corpus), (e) anything else you find from code reading. Rank by expected saving per risk. Say which are measured vs assumed.
2. Write the equivalence gates NOW, before any run: seed noise anchors are 1.33 meV (GPT-T 500K seed range) and 1.63 meV (100K init spread); deterministic eager is bit-identical across repeats. Propose a ladder: CPU exactness (fp64/fp32 loss+grad equal within tolerance on real batches vs eager, padded vs unpadded), then a short GPU bitwise or tolerance check, then a 2-seed full-length check. Absolute floors included.
3. Build what can be built and tested on CPU: padded C1 step wrapper, sync-free pair_index, CPU equivalence tests (padded vs unpadded real batches: loss and gradients), a GPU-request script that is ready to run but is NOT run. Capture itself cannot run on CPU; make the code fail loudly on non-CUDA with a clear message and keep a CPU eager fallback path for testing.
4. Write DESIGN.md (plan, ranked levers, gates written beforehand, expected speedups with assumptions), GPU_REQUEST.md (exact commands, minutes, VRAM, what each result decides; assume the card is free for 30-60 min), PROGRESS.md in experiments/pcqm_c1_graph_speed_20261212/. Commit on the branch only (commit message ends with: Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>). Run platforms/local/infra_budget.py and tests/test_documentation_navigation.py before commit only if you changed non-experiment files (you should not).

Delegate: repo search/test runs to Haiku subagents, code writing to Sonnet subagents; you decide. Report back in under 30 lines: ranked levers, gates, what is built, what GPU time you ask for, open risks.
