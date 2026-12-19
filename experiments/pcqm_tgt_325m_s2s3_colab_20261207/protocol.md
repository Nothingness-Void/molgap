# Protocol (registered after the run, 2026-12-19)

This file records what was run; it was not frozen before training. `train_config.json` holds the recipe.
Question: does the 500K two-stage recipe (M2 pretrain, then M3 and C1 back ends on a frozen M1 front) train at 3.25M rows on Colab?
Role use: development rows not used. Tail holdout v1 scored once on 2026-12-07 (before this record). Official validation and test untouched.
Hardware: Colab, stage 2 on L4, stage 3 on A100 (per run_provenance; the switch is not logged). Seed 42. No gate was set; see `decision.md` for the reading rules.
