# Mechanism & Failure-Mode Attribution: `pcqm_tgt_neural_dist_500k_20261204`

- **Outcome**: `POSITIVE_UNDER_CONTRACT` (`KEEP`), no failure mode triggered (`failure_mode: null`).

## Verified Mechanism Evidence
1. **Explicit 3D Conformer Inference (`M1`) Is Real and Beats RDKit ETKDG Without 3D Compute**:
   - On 50K dev, `M1_molmean` cuts long-range (`SPD >= 4`) heavy-atom distance error by `26.98%` vs topological lookup (`0.3848` vs `0.5270 Å`), and on 4,980 molecules beats unoptimized RDKit ETKDG (`0.3057` vs `0.4729 Å`, contact AUC `0.9751` vs `0.8639`).
2. **Stage 2 (`M2`) Relies Strongly on the 3D Distance Channel (Not Plain Multitask Regularization)**:
   - Zeroing the distance input degrades `M2_sigma015` from `56.931 meV` to `291.128 meV` (`+234.20 meV`); shuffling distances degrades it to `715.269 meV`.
3. **Train/Inference Distribution Alignment Drives the Largest Stage 3 Margin (`−2.14` to `−2.59 meV`)**:
   - Across both `M1_molmean` and `M1_softbin`, training Stage 3 with `M2_sigma015 + Categorical sample` (`91.855 / 92.387 meV`) outperformed `M2_sigma020 + argmax` (`94.449 / 94.523 meV`) and flipped `K=8 - K=1` from `+1.18 meV` (mismatch under argmax-trained `M3`) to `−1.72 / −2.47 meV` (genuine conformer marginalization).
   - Keeping `M2` in clean `eval()` at `K=8` (`k8_sample_m1_only_dropout_mean`) further improved every arm by `0.44–0.95 meV` (`91.159 meV` on the winner), showing that Stage 1 conformer sampling provides the useful ensemble diversity while `M2` dropout adds noise.
4. **Sharp vs Blurred Stage 1 Posterior Trade-Off**:
   - `M1_molmean` (`ce_pair = 1.085`) beat `M1_softbin` (`ce_pair = 1.620`) by `0.53–0.78 meV` overall, while `M1_softbin`'s higher draw spread (`0.248` vs `0.194 Å`) slightly improved `non_aromatic`, `cooh`, `ring_ge7`, and `hard10` (`317.96` vs `321.04 meV`) and lowered residual correlation with `GPTrans-T`/`DeMol` (`0.847/0.852` vs `0.862/0.867`).

## Remaining Unresolved / Alternative Explanations (`insufficient_evidence` until tested)
- **Parameter / compute count vs single-backbone 2D**: Two sequential 5.87M backbones (`11.74M` total, `130` combined stage passes) use more capacity than a single 5.87M 60-pass `GPTrans-T`, though prior 500K capacity scale-up (`DeMol L=12`, `SSWL-m/x`) and single-backbone 3D distillation (`Stage 1B`, `−1.12 meV`) yielded `<= 2.5 meV` vs this architecture's `−10.12 meV` (`−5.50 meV` OOF blend gain).
- **Explicit hydrogen geometry omitted from heavy-atom `M1 -> M2` interface**: Subsequent 100K probe (`tgt-m1-h-upgrade-100k-20261205`) showed adding heavy-anchored hydrogen supervision to `M1` improves hard slices (`non_aromatic −2.83 meV`, `hard10 −4.03 meV`), leaving direct Stage 1 -> Stage 2 H-channel feeding untested (`insufficient_evidence`, queued next at 100K).
- **Full-scale 3.25M transfer**: Single seed at 500K; 3.25M `tail_holdout_v1` transfer remains unmeasured.
