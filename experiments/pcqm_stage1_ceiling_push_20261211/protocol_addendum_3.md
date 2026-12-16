# Addendum 3: tighter claims (written 2026-12-12 ~02:15 JST, before any wave-1 or local-arm dev result; Opus review)

SPD1/SPD2 pairs hold only ~7% of the summed lt8 error (SPD3 ~13%, SPD>=4 ~80%), but removing part of that 7%
can pass the 0.0037 A gate without touching conformer ambiguity. So:

1. "Progress against the conformer ceiling" additionally requires ge4_lt8 MAE AND rotatable valley error to
   improve with paired CI below 0. An arm that only passes the overall lt8 MAE gate is a "readout precision"
   gain: it may be stacked into the recipe, and is reported as such.
2. Seed noise: if |base - M1| >= 0.0037 A, or an arm's margin is under twice that difference, it needs a second
   seed (with base) on Kaggle before stage 3.
3. `l1head` is scored with `--cand-readout value` (its continuous head).
4. Stage 1 wording: "the reproducible generator chain cannot serve as a teacher; the ceiling itself is not yet
   quantified" replaces "ceiling stands". The preregistered label in protocol.md is kept as the record.
