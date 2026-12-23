# Progress

- 12-23 15:06 JST: pushed `nothingnessvoid/molgap-stack-polar-half-500k` v1 from `53e523f4b` (wall cap 6 h).
- 12-23 15:18 JST log: both cards, `POLAR_H_CHECK` 653965 / 77326 in both lanes, front initial weights differ between
  lanes (the hashes differ from the Windows ones of the local smoke), front pass 2 = 151 s, VRAM 2.0 GB.
- Expected (estimate): front ends about 16:40, first C1 `TRAIN_LOG` about 16:55, kernel ends about 18:45 JST.
- Check at about 17:00: `FAST_BACKBONE compile`, `STAGE1_FRONT`, first C1 `TRAIN_LOG` (expected 300-400 s; 500 s or
  more suggests it runs eager or recompiles). Inductor compilation of C1 behind a half front with H has not run before.
  Log: `platforms/kaggle/check_logs.py nothingnessvoid/molgap-stack-polar-half-500k --all --tail 20000`
  (set `PYTHONIOENCODING=utf-8`).
- Then: `pair.py retrieve` into `D:/molgap-artifacts/stack-polar-half-20261223/retrieved`; `score.py --step sel`
  (GPU, through `local_sched`), `--step judge --out result.json`; decision.md; close.
- If C1 failed: retrieve first (the front is kept), then resume by `resume.kernel` in both arm.json; if Kaggle will not
  mount an errored version, use `resume.dataset` + `local_dir`.
- 12-23 18:35: retrieved (both lanes 35 + 20 passes complete). `judge` without sel: DO_NOT_ADOPT (stack - heavy +0.02 meV
  [-1.24, +1.12]). Report-only sel job `1223-183206-stack-sel` queued in `local_sched` (waits for free RAM). After it:
  `score.py --step judge --retrieved D:/molgap-artifacts/stack-polar-half-20261223/retrieved --out result.json`, decision.md, close (STOP).
- 12-23: sel inference done; judged DO_NOT_ADOPT; decision.md written; closing as STOP.
