# Tree-view residual-correlation probe (local CPU, one run), 2026-11-29

Track B, local only. Not a submission, not a closure of any model family. No
backbone training, no remote job.

## Question
Is a tree model on RDKit descriptors and Morgan counts a "different view"? That
is: is the signed-residual correlation of such a model with the existing graph
experts clearly below the 0.85-0.89 seen between graph models
(`D:/molgap-artifacts/expert_corr_dev_20261129/`, 44 models, dev rows
500000..549999)?

## Prior-attempt review (RML lookup was unavailable)
`rml lookup` fails here: `research_memory/derived/trajectory_index.json` is
missing from this checkout. Used instead: `research_memory/derived/families/residual_corrector.md`,
and a grep of `experiments/` and `research_memory/` for fingerprint, descriptor,
GBDT, LightGBM and XGBoost.

- `pcqm_pairnorm_residual_2d_p0`, `pcqm_residual_block_transfer`,
  `pcqm_residual_spread_fit`: RDKit descriptors + Morgan 1024 + HistGBM fit on
  the backbone's **residual** (post-hoc corrector). Closed. The family page says
  "closed for post-hoc 2D descriptor residual trees on these backbones; only a
  genuinely different mechanism under a new protocol reopens".
- `pcqm_c2_xtb_diagnostic`: xTB features in the same post-hoc residual tree.
  Closed, "no further post-hoc residual tree sweep".
- `pcqm_gptrans_chemical_aux`: descriptors/fingerprints as auxiliary training
  targets for a graph model, not as a stand-alone expert.
- `pcqm_expert_oracle_feasibility`: HistGBM used only as a gate over existing
  experts.
- `experiments/_closed/legacy/head_posthoc` (2026-07): LightGBM residual and
  stack heads on an old v3 model. Closed legacy.
- Not found: a tree model trained directly on the Gap label from descriptors and
  fingerprints, scored for residual correlation against the 500K experts.

Why this is a different mechanism: the tree is a stand-alone expert trained on
the label with official train rows only. It has no residual target, no dev fit,
and does not read any expert prediction. The question is about error geometry
(a correlation), not about correcting an expert.

## Frozen design (written and committed before any feature build or training)
- Rows: official train rows only. Fit rows 0..449999. Early-stopping rows
  450000..499999 (inside the experts' 500K train block; the tree never trains
  on them). Dev rows 500000..549999 are predicted once and never used for
  fitting, early stopping or any choice. The CSV reader stops after idx 549999.
  No tail (3,250,000+), official valid or test row is parsed.
- Target: `homolumogap` (Gap, eV, same labels as the experts); MAE in meV.
- Features (2,265): all 217 RDKit `Descriptors.CalcMolDescriptors` values
  (rdkit 2025.3.5, order of `Descriptors._descList`, missing -> NaN, inf -> NaN,
  clip +-3e38 in float64 before the float32 cast) + Morgan **count** fingerprint
  radius 2, 2048 bits (counts clipped at 255). SMILES from the raw OGB CSV.
- Model: LightGBM 4.7.0, `objective=regression_l1`, `metric=l1`,
  `learning_rate=0.05`, `num_leaves=255`, `min_data_in_leaf=50`,
  `feature_fraction=0.5`, `max_bin=255`, up to 2000 rounds, early stopping
  100 rounds on the early-stopping rows, `deterministic=True`, `num_threads=6`,
  seed 42. No refit on the full 500K. One run. If it crashes, fix and rerun the
  same config.
- Dev predictions go to `D:/molgap-artifacts/tree_view_probe_20261129/development_predictions.pt`
  (`source_idx`, `target_eV`, `prediction_eV`: the layout the expert loader reads).
- Expert loading, row alignment and de-duplication are copied from
  `expert_corr_dev.py` (44 distinct models). The new script does not import or
  run that file, so the earlier outputs stay untouched. Tree labels are also
  checked against the CSV (max abs diff < 1e-5 eV).

## Measurements (signed residual = prediction - label, Pearson r on 50,000 dev rows)
1. r(tree, expert) for each of the 44 experts: mean, min, median, max, and mean
   and min per family (GPT-T, DeMol, Cutlass/GRIT, K1).
2. r(tree, e) for the four named experts E4 = {demol_droppath010_best,
   demol_no_droppath_best, k1_muon_wd1e5_s42, totalbudget_b_16x256}, and the mean
   pairwise r among E4.
3. Equal-weight dev MAE (meV) of the best 2-set, 3-set and 4-set from E4 alone,
   and from E4 + tree (best set containing the tree, plus the full 5-model
   mean). No weights are fitted.
4. Exploratory extra: best 2- and 3-sets containing the tree over all 44 experts.
5. The tree's own dev MAE is reported next to every correlation figure.

## Decision rule (frozen)
"Different view" = mean residual correlation of the tree against the 44 graph
experts < 0.80. Otherwise: not shown to be a different view in this setting.
No other gate is added. Facts only; wording limited to this setting.

## Known limits (declared now)
- A weak model can show low correlation by default (the 2026-11-27 SMILES probe
  showed this). The tree MAE is reported with every figure; the rule is not changed.
- Dev rows chose the experts' checkpoints, so expert dev MAE is optimistic. The
  tree used no dev rows. Ensemble figures are exploratory, not promotion evidence.
- One seed, one config, 450K fit rows (not 500K) because of the early-stopping slice.

## Time estimate (descriptor speed measured on 200 molecules)
Descriptors about 3.8 ms/molecule serial. 550K molecules on 6 workers: about
7-10 min. LightGBM fit, 450K x 2,265, 6 threads: estimate 20-60 min. Analysis:
under 2 min. Disk: about 1.6 GB of features (uint8 counts + float32
descriptors), outside Git.
