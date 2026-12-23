# Protocol (registered after the run, 2026-12-23)

This file records what was run; it was not frozen before training. `train_config.json` holds the recipe.
Question: does the DeMol3D back end (stage 2 pretraining, then stage 3 with sampled distances on the frozen full-scale M1 front)
complete at 3.25M rows on an IMS A100? No rule, hypothesis or budget was registered before the run.
Role use: development rows not used. Tail holdout v1 scored once before this record. Official validation and test untouched.
The trajectory says `record_mode: prospective` only because `finalize` accepts no other mode; it has no prospective authority.
