# N1 Decision: Polar-H + 4x FFN + Linear/Decay Recipe (500K Back Stage)

- **Verdict**: **STOP** (do not advance to N6 full-scale; note 2-seed K=1 mean delta `+0.402 meV` is within the `< 0.5 meV` unattributed band due to `--fast` FP16 `~+0.24 meV` offset, so strictly `insufficient_evidence` for net degradation vs FP32 baseline, but clearly fails the `<= -1.0 meV` advance gate and `<= -0.4 meV` signal line even after subtracting `+0.24 meV`).
- **Measured results (49,000 dev rows `[501000, 550000)`, final EMA, paired row-by-row vs archived polar-H FP32 `lambda=0.1`)**:
  - `s45` (T4 `--fast`, 20 passes, 8 GradScaler skips, `2.97 CU` est):
    - K=1: `90.029 meV` vs `89.464 meV` (**`+0.566 meV`**, 95% row-bootstrap CI `[+0.340, +0.805]`)
    - K=8 mean: `89.636 meV` vs `89.122 meV` (`+0.513 meV`, CI `[+0.262, +0.769]`)
    - 50K dev trajectory: best epoch 14 (`89.316 meV`) -> final epoch 20 (`89.693 meV`).
  - `s46` (T4 `--fast`, 20 passes, 8 GradScaler skips, `2.84 CU` est):
    - K=1: `89.978 meV` vs `89.740 meV` (**`+0.238 meV`**, 95% row-bootstrap CI `[+0.014, +0.459]`)
    - K=8 mean: `89.848 meV` vs `89.515 meV` (`+0.333 meV`, CI `[+0.082, +0.571]`)
    - 50K dev trajectory: best epoch 17 (`89.524 meV`) -> final epoch 20 (`89.717 meV`).
  - **2-seed mean**:
    - K=1: **`90.004 meV`** vs `89.602 meV` (**`+0.402 meV`**, 95% row-bootstrap CI `[+0.228, +0.570]`, excludes seed noise).
    - K=8 mean: `89.742 meV` vs `89.319 meV` (`+0.423 meV`, CI `[+0.238, +0.606]`).
    - K=8 median: `89.868 meV` vs `89.368 meV` (`+0.501 meV`, CI `[+0.301, +0.693]`).
- **Artifacts**: `D:/molgap-artifacts/watch/pull/pcqm_n1_polar_ffn4x_recipe_500k_20261225.s45/` and `.s46/` (both runtimes pulled cleanly and stopped).
- **Likely reason**: Raising FFN capacity to 4x (`10.61M`) while cutting weight decay 50x (`0.05 -> 1e-3`) and decaying auxiliary `lambda_denoise` down to `0.02` caused clear late-epoch overfitting on 500K polar-H (`+0.38` and `+0.19 meV` drift from best epoch to epoch 20), compounded by `--fast` FP16 overhead (`~+0.24 meV` measured without polar-H). The prior `-0.52 meV` non-polar gain did not stack additively with polar-H.
