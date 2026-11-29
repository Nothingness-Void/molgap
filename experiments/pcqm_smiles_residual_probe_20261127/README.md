# SMILES residual probe 20261127

- Status: NO_VERDICT. Gate G0 not passed: dev MAE 333.1 meV against the 209.6 meV limit (weak model).
- No RML trajectory was registered. This is not a closure, and no family or infrastructure was built on it.
- Files: protocol.md, smiles_probe.py, probe_s42.json (seed 42, 3.3M-param SMILES Transformer, 100K train).
- Memory note: project_smiles_probe_20261127 (the r(S,G42) vs r(G42,G43) comparison is not evidence, because the model is weak).
- Retrying needs a pre-registered v2 recipe (regularisation) and Opus approval first; do not tune on dev rows.
- Kept as a preservation branch from archive; do not merge into molgap-desktop.
