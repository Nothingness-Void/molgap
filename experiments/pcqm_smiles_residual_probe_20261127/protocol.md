# SMILES residual probe (local, one-off), 2026-11-27

Question: does a small from-scratch SMILES sequence model make errors that are
less correlated with GPT-T than two GPT-T inits are with each other? This is a
gate before any new-family infrastructure. It is not a submission and not a
closure. Opus ruling: this session, 2026-11-27.

## Frozen before running
- Train rows: source_idx 0..99999 (fixed 100K train). Eval rows: 100000..149999
  (fixed 100K dev). Nothing else is read: no tail (3,250,000+), no official
  valid or test. SMILES come from `data/raw/pcqm4m-v2.zip` (`idx<150000` only).
- Reference residuals (existing files, no new GPT-T run):
  - G42: local s42 `development_predictions.pt` (dev MAE 139.748 meV)
  - G43: IMS s43 `j2_gptt_100k_s43_dev100.pt` (dev MAE 139.185 meV)
  Different platforms (same torch 2.7.1). Recorded as a caveat.
- Model: regex-tokenized SMILES, 4-layer Transformer, d=256, one seed (42),
  no test-time augmentation, no random-SMILES augmentation. Pass count and
  schedule are fixed in the script before the first full run.
- Checkpoint choice: final EMA only. No selection on dev rows.

## Gates (signed residual = prediction - truth, Pearson r on dev rows)
- G0 validity: S dev MAE <= 1.5 x G42 dev MAE (<= 209.6 meV). Fail: "no
  verdict, weak model"; no infrastructure.
- G1 diversity: r(S,G42) <= r(G42,G43) - 0.07. Fail: close the SMILES route.
- G2 ensemble (reference only): fit equal/weighted blend on dev 100000..124999,
  score on 125000..149999; compare mean(G42,S) with mean(G42,G43).
- Report S single-model MAE as a record only.

## Caveats
- 100K correlations are not full-scale conclusions.
- Only G0+G1 pass justifies asking the user about a new family. G2 weak = weak
  signal. Nothing is submitted tonight.

## Result (run once, as frozen)
G0 FAIL: S dev MAE 333.1 meV vs limit 209.6 (G42 139.7, G43 139.2). Verdict:
"no verdict, weak model". Train L1 fell to 0.03 (std units) while dev stayed
far worse, so it overfit at 100K rows. r(S,G42)=0.417 vs r(G42,G43)=0.839 passes
G1 numerically, but a weak model gives low correlation by default, so G1 is not
evidence. G2: best blend (w_G42=0.98) 153.1 meV vs mean(G42,G43) 145.9 on the
second half: no ensemble gain. No infrastructure was built. Files: probe_s42.json,
smiles_probe.py.
