# Acyclic-scaffold interleaved-order collision count (local CPU, one run), 2026-11-29

Track B, local only. No training, no GPU, no submission, no remote job, no label read.
Not a closure of any model family.

## Candidate (as pasted, claims unverified)
"Keep the sample set, weights and loss unchanged; reorder examples inside one pass so
molecules with the same acyclic scaffold land in different batches." Falsifier given with
it: reproduce the seeded shuffle for the 500K view; count same-batch same-scaffold
collisions against a null; confirm zero dropped samples; kill if the collision rate is not
materially above the null or the sample set would change.

## Prior-attempt review (RML lookup returns no card for any sampling term)
`rml lookup --term/--mechanism` for oversample, reweight, curriculum, scaffold, sampler,
batch, order, shuffle returned zero cards. Fallback: grep of `experiments/` and
`research_memory/derived/`. Findings:
- `pcqm_direction_screen_100k_20261114` (K1, 100K, 40 epochs, 50K dev, closed
  NEGATIVE_UNDER_CONTRACT). `k1_oversample` +5.13 meV and `k1_lds` +5.84 meV vs the
  in-round K1 mean 141.02 meV: verified in its `decision.md`. Facts the candidate omits:
  `oversample` gives weight 2 to rows with a radical or no aromatic ring (sampling
  weights, same draws per epoch, so it changes the sample set); `lds` reweights the
  loss, not sampling. One seed each, row-bootstrap CI only, 100K not 500K, noise floor
  1.63 meV. Neither changes batch order.
- `pcqm_input_pipeline` (terminal_decision.md), `family_checkpoint_efficiency`
  (audit.md, attribution.md): block-local and random-window bucket sampling were
  tested for **speed** only (node-length padding). No accuracy readout, no scaffold key.
- `pcqm_pairnorm_residual_2d_p0/decision.md`: all acyclics share the empty Murcko
  scaffold; acyclics are 4.13% of absolute error. No sampling test.
- Not found: any test of scaffold-aware batch composition or within-pass order for
  accuracy. So this is not a repeat of the oversampling or reweighting results; it is
  a different mechanism (order only) that no record answers.

## What the 500K runs really use (checked, not assumed)
- 76 of 76 `recipe.json` files with a 500,000-row train block (GPT-T and K1, 60 passes)
  have `batch_size` 128, `sampler=torch-pass-randperm`, `drop_last=true`.
- Batch 1024 appears only in the GPT-T b1024 runs (`pcqm_gptrans_width_500k_20261117`,
  runner `platforms/colab/pcqm_k1_b1024_production/train_full_b1024.py`), same sampler
  class, same `torch-pass-randperm`, `drop_last`.
- Batch 256: no 500K recipe found (`16x256` in expert names means depth 16, width 256).
  It is run as exploratory only.
- The candidate's "drop the final 32 rows" holds for batch 128 and 256
  (500000 - 3906*128 = 32; 500000 - 1953*256 = 32); at 1024 it drops 288.
  `drop_last=true` drops N - nb*B random rows per pass (a different set each pass).
  "Zero dropped samples" is therefore not available under the current sampler;
  the testable claim is "the kept and dropped sets are identical to the baseline".

## Sampler to reproduce
`molgap.family_training_data.PassBatchSampler(rows=500000, batch_size=B, seed=S,
algorithm="torch-pass-randperm", pass_index=P, drop_last=True)`: order =
`torch.randperm(500000, generator=Generator().manual_seed(S+P))`, batches are
consecutive slices, the last `500000 - nb*B` positions are dropped. The script imports
the class from this worktree's `src` and asserts it equals the explicit `randperm`
code. Local torch must be 2.7.1 (the IMS version). Seeds S in {42, 43, 44}
(42 = sampler seed of the 500K width runs), passes P in {0, 1, 2}: 9 permutations per B.
B in {128 (real, all 500K recipes), 1024 (real, b1024 runs), 256 (exploratory)}.

## Rows and key (frozen before any count)
- Rows: source idx 0..499999 of the raw OGB CSV (`pcqm_fixed_500k_v1` train role).
  The reader stops after idx 499999 and keeps only the SMILES column. No label is
  parsed. Tail (3,250,000+), official valid, test and the 50K dev rows are not parsed.
  Position in the dataset equals the source idx.
- Primary key P ("acyclic skeleton"): molecules with zero rings (RDKit `RingInfo`
  NumRings == 0). Key = canonical SMILES of the heavy-atom skeleton with every atom set
  to carbon, every bond to single, charges, isotopes, radicals, stereo and hydrogens
  removed. Rings-bearing molecules have no P key and never collide under P.
- Group threshold: a key counts only if its group has >= 20 members among the 500,000
  rows (g_min = 20). Exploratory thresholds 2 and 200 are reported beside it.
- Exploratory X1: all acyclic molecules are one class (the empty Murcko scaffold).
- Exploratory X2: generic Murcko scaffold (`MakeScaffoldGeneric` of
  `GetScaffoldForMol`, canonical SMILES) for ring molecules, g_min = 20.
- Unparsable SMILES get no key and are counted.

## Measurements, per (key, B, seed, pass), then pooled over the 9 permutations
1. Observed same-batch same-key pair count O = sum over batches and keys of C(c,2),
   from the real sampler batches.
2. Analytic null Z = sum_k C(n_k,2) * nb*B*(B-1) / (N*(N-1)), n_k = group sizes over
   all N = 500,000 rows (probability that two given rows are both kept and in one batch).
3. Ratio R = O / Z (pooled sum of O over the 9 permutations / pooled Z), and the
   per-permutation min, max and SD of R.
4. Exposure E: share of keyed kept rows with at least one same-key batchmate; and share
   of all kept rows.
5. Ideal-interleave floor F: with q = n_k // nb, r = n_k % nb among the kept rows,
   F_k = r*C(q+1,2) + (nb-r)*C(q,2), summed over keys (pigeonhole minimum).
6. Concrete interleave: keyed kept rows are dealt to batches round-robin (group by
   group, one running pointer), remaining slots are filled with the other kept rows in
   their original order. Report the pairs achieved O_i, and assert per permutation:
   (a) the interleaved order is a permutation of the baseline kept rows (same set,
   multiset equality), (b) the dropped set equals the baseline dropped set, (c) the
   count of rows is nb*B, (d) O_i >= F.

## Decision rule (frozen)
KILL if any holds:
- (K1) primary key, B = 128, pooled R < 1.25 ("not materially above the null"); or
- (K2) any assertion in item 6 fails (the sample set would change).
Otherwise: worth a training screen request (still needs its own protocol and user
authority; this probe releases nothing).
Expected outcome, written before the count: the sampler is a uniform random permutation,
so O is the null by construction and R is about 1.00. KILL via K1 is expected. The rule
is not changed after the count and the null is not redefined. E, F and O_i are reported
as facts (size of the possible effect), not as gates.

## Known limits (declared now)
- The ratio test cannot show an effect of the interleave on accuracy; it only sizes
  the collision exposure. No accuracy claim is made either way.
- One local torch build for the permutation; torch 2.7.1 matches IMS, not asserted
  for every Kaggle runtime.
- Seeds/passes are a sample of the 60 passes x seeds; R is expected flat across them.

## Time estimate
Parsing 500K SMILES with RDKit on 6 workers: about 2-4 min. Counting: under 2 min.
No GPU. Outputs under `D:/molgap-artifacts/scaffold_interleave_diag_20261129/` (keys, logs);
small summary JSON in `results/`.
