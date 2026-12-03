# Hard-molecule backbone, 100K: evidence review and design

[protocol.md](protocol.md) owns the rules, thresholds and cost. This page owns the evidence review, the mechanism and
the next steps. Candidate stage: only this directory is new; no shared trainer, verifier, test or doc changed. The code
is written and rehearsed locally (section 7). Submission and results are recorded in `receipts/` and later commits.

## Files

| File | Role |
|---|---|
| `models.py` | The two arms (`primitive`, `atom`); the only model code |
| `check_model.py` | Shape, permutation, padding, parameter and timing check on real train rows; forward and backward only, no optimizer step |
| `repro_hard_points.py`, `evidence/hard_points_repro.json` | Own re-derivation of the hard classes from `table_70k.csv` (rows 500,000-569,999 only) |
| `slice_membership.json`, `make_slice_membership.py` | Frozen label-free slice flags for the 50,000 development rows (SHA-256 in protocol). The script regenerates the file from `table_70k.csv` (`D:/molgap-artifacts/hard_molecule_causal_20261203`, flags from its `s1_features.py`) and checks it is identical: `.venv\\Scripts\\python.exe make_slice_membership.py TABLE.csv slice_membership.json --check`. It reads RDKit flag columns and `row` only, never `gap_eV` or `e2d` |
| `run.py`, `build.py`, `analyze.py` | Trainer (four runs), kernel builder with receipt, mechanical readout |
| `trajectory.json`, `costs/` | One prospective record for this experiment (arm 2 is its control) |

`run.py`, `build.py`, `analyze.py` are adapted from `experiments/pcqm_ppgn_sswl_500k_20261203/` (section 7).

## 1. Evidence review (RML `lookup`, `levers`, `cards`; run on this branch)

Every row is a closed trajectory. "Why it is not this run" is the information-flow difference.

| Route | RML id (decision) | Terminal | Failure | Why not a repeat |
|---|---|---|---|---|
| TokenGT bond tokens added to GPT-T | `T-pcqm-gptrans-tokengt-bond-100k-20261117-s42-tokengt_bond` (`experiments/pcqm_gptrans_tokengt_bond_100k_20261117/decision.md`) | NEG, +1.236 [+0.28,+2.17] | `below_gate` | There bonds join GPT-T's pair-state attention as extra tokens. Here there is no pair state, atoms are the only queries and bonds/groups are keys only |
| Standalone TokenGT | `T-pcqm-gptrans-tokengt-100k-20261113-s42-tokengt` (`.../pcqm_gptrans_tokengt_100k_20261113/decision.md`) | NEG, +67.78 | `endpoint_regression` (underfit) | Chebyshev node/edge tokens without distance; ours has a dense distance bias |
| Unified graph GT (atoms, bonds, chordless rings, shared attention, sparse relation bias) | `T-pcqm-unified-graph-gt-100k-20261128-s42-unified_graph_gt` (`.../pcqm_unified_graph_gt_100k_20261128/decision.md`) | NEG, +65.52 | `endpoint_regression` | **Closest neighbour.** Tokens of three kinds attend to each other and carry state. Ours: only atoms query, primitives are rebuilt each layer and never attend, kinds are separate softmaxes, bias is dense. Same underfit risk, see section 6 |
| K1 line-graph bond attention | `T-pcqm-k1-line-graph-bond-500k-20261118-s42-muon_line_graph` (`.../pcqm_k1_line_graph_bond_500k_20261118/decision.md`) | STOP_FOR_COST at pass 40 of 60 | candidate +3.14 at pass 40 after an early lead | Bond-to-bond attention inside K1 (needs persistent bond state). Ours: atoms read bonds |
| K1 RRWP mixer, GRIT, GPT-T RRWP | `...pcqm-k1-rrwp-mixer-500k...` STOP_FOR_COST; `T-pcqm-grit-spse-100k-20261118-r2-s42-grit_spse` NEG +14.51; `T-pcqm-gptrans-rrwp-pairffn-100k-20261118-s42-rrwp_pairffn` NEG +0.64 | closed | `endpoint_regression`, `below_gate` | Random-walk pair encodings. We add none |
| GECO, lineage of sequence/convolution | `T-pcqm-geco-2d-100k-20261128-s42-geco_2d` | NEG, +28.30 | `endpoint_regression` | Different operator |
| GPS++ atom/bond/molecule MPNN | `T-pcqm-gpspp-mpnn-100k-20261124-s42-gpspp_mpnn` | NEG, +3.09 [+2.00,+4.18] | none recorded | Persistent bond state with local passing; ours has none |
| Ring identity, shared-bond rings (DeMol-CIN) | `T-pcqm-demol-ring-identity-100k-20261125-s42-ring_mean` NEG +0.78 `below_gate`; `T-pcqm-demol-shared-bond-rings-100k-20261126-s42-shared_bond_ring` NEG +0.07 | closed | no gain | Ring tokens inside DeMol. We add no ring token |
| Motif-site pooling | `TC-ims-newroutes-100k-20261128-motif-site-100k-s43` (`.../pcqm_ims_newroutes_100k_20261128/decision.md`) | NEG, +26.15 dev | `confounded_change` | Coarse motif pooling plus three local GINE layers, both changed at once |
| K1 functional-group token, conjugated hyperedge, motif hierarchy, bond-type/atom-pair local | not RML cards; `experiments/pcqm_k1_complete_local_audit/historical_evidence.md` rows `TC-k1-functional-group-token-100k-s42` (POSITIVE_BELOW_GATE, -1.54), `TC-k1-conjugated-persistent-100k-s42` (-1.27, below gate), `TC-k1-motif-hierarchy-100k-s42-v3` (NEG +0.34), `TC-k1-bond-type-local-100k-s42` (NEG +1.58) | closed | below the 3 meV gate | One sparse group branch inside K1. The group-token decision (`origin/molgap-server:experiments/pcqm_k1_functional_group_token_100k/decision.md`) closes "another parallel group-token branch" and allows chemistry roles to condition a selective relation mechanism. Ours is a standalone backbone, so it is not that branch, but it is the nearest signal (-1.54 meV, CI wholly below 0) |
| Extremal (max/min) readout | `T-pcqm-k1-extremal-readout-100k-s42-candidate` NEG +3.33 | closed | no gain | We keep mean readout; this is why site-competition readout is not recommended (C3) |
| PPGN / SSWL (independent backbones) | `T-pcqm-ppgn-500k-20261203-s42` NEG (E +0.152, `STOP`, "lost_at_scale"); `T-pcqm-sswl-500k-20261203-s42` INCONCLUSIVE (E -3.337) (`experiments/pcqm_ppgn_sswl_500k_20261203/decision.md`) | closed | PPGN `lost_at_scale` | Context: independent dense-pair backbones trailed GPT-T at 100K (r 1.170, 1.215) |

`rml levers` on families `pcqm-k1-init-noise-100k` and the GPT-T 500K init-noise family gave the noise floor (protocol).
Result of the sweep: no closed trajectory tests atoms attending to typed bond and radius-1 group tokens as keys and
values in a pair-state-free backbone. The 100K record shows that every standalone non-pair backbone lost 14-67 meV
(GRIT, GECO, unified-GT, TokenGT) or 3 meV (GPS++). That is the main risk; the protocol reads curves and a hold branch before any scale decision and does not use an absolute cut.

## 2. Hard points: what a re-derivation on non-protected rows says

Rows 500,000-569,999 only (70,000; 69,999 sanitized). Own strata (size, rings, aromatic rings, rotatable bonds, gap
bin) and own estimator, not the earlier `s2_match.py`. Matched difference in P1 2D error, meV (earlier summary in
brackets): no aromatic ring +59.8 (+63.2); acyclic +28.0 (+31.9); ring >= 7 +34.7 (+34.8); stereo C=C +20.9 (+20.8);
imine/azo +11.4 (+12.1); secondary amine +11.1 (+10.1); carboxylic acid +56.4 (+56.2); tertiary amine +21.2 (+21.9).
**Reproduced** (6 gap bins in the committed `repro_hard_points.py`; finer gap bins were tried once outside it and are not cited). Union of the four structural classes: 36 % of rows, 49 % of absolute error (MAE 140.7 vs 83.2).
**Not reproduced or heterogeneous:** bridgehead is +25 overall but -7.6 [-16.8,+13.1] in the neutral, non-radical,
5-95 % gap cohort; radical and zwitterion are confounded (matched about 0 / +5). Inside 2+ aromatic rings (the
OLED-like subset, 15 % of rows) the picture changes: stereo C=C +62, imine/azo +44, secondary amine +25, while tertiary
amine (-11) and carbonyl (-8) flip sign. The classes are post hoc, the cohort is cut on the gap label (descriptive only,
not Q4 and not used for any gate), and the four-quadrant (Q1/Q2/Q4) figures are not reproduced here and not used.
Causal reading (matching, not intervention): difficulty follows chain/linker and non-aromatic topology, not an element.
3D-curable classes (acid, tertiary amine, O>=3, carbonyl) cannot be fixed by a 2D architecture. This design does not target them.
Caveat for the target: PCQM molecules are small. The hard union is mostly non-aromatic; the OLED-relevant part
(aromatic units joined by C=C, C=N, N-H linkers) is a small subset (in the 2+ aromatic-ring neutral cohort of the 70,000 rows: 489 stereo-C=C, 764 imine/azo, 1,628 secondary-amine rows; the sign and size come from few rows).

## 3. Three candidate mechanisms

| | Information flow | Recommendation |
|---|---|---|
| **C1 Primitive-keyed atom attention (PKA)** | Atoms are the only queries. Keys/values come from bond tokens and radius-1 group tokens rebuilt every layer from atom states and typed bond/atom codes. No pair state | **Recommended** |
| C2 Linker-path attention | Keys are typed non-ring linker paths between ring/pi systems (sequence-pooled path tokens) | Backup. Matches the stereo C=C / imine / chain classes best, but needs path extraction on CPU (new preprocessing, unmeasured cost) |
| C3 Frontier-site two-query readout | HOMO and LUMO queries pool over group tokens with max/min-like logits | Rejected: extremal readout already NEG (+3.33), and it is a readout, not a backbone |

Why C1: it is the only candidate that is a complete backbone, needs no preprocessing (everything is derived on GPU
from the loader's atom, bond-code and distance tensors), changes who is a key (bond and group identity, not atom
pairs) and has a clean one-factor control.

## 4. C1 forward (tensor level)

Input: `atom [B,n,9]` (OGB features), `bond [B,n,n]` code `1 + type*12 + stereo*2 + conj` (0 none, 61 codes),
`dist [B,n,n]` (0-8, 9 unreachable), `valid [B,n]`. Width D=256, 6 layers, 8 heads of 32 (heads 0-3 on bonds, 4-7 on groups).
1. `h = sum_k Emb_k(atom_k) * valid`, shape `[B,n,D]` (nine feature embeddings summed).
2. Layer, `x = LN(h)`, `q = Wq x -> [B,n,8,32]`.
3. Bond tokens, one per undirected bond `(u,v)`, list `[E]` padded to `[B,M,D]`:
   `z_b = LN( Emb_bond[code] + W [x_u + x_v | |x_u - x_v|] )` (order invariant).
4. Group tokens, one per atom c (radius-1 environment):
   `z_g[c] = LN( W2 (x_c + sum_{j bonded to c} gate[code_cj] * Wn x_j) )`, gate is a learned per-code vector (init 1), summed with `index_add`.
5. Bonds: `logit[i,m,h] = q_i,h . (Wk z_b[m])_h / sqrt(32) + B_bond[min(d(i,u),d(i,v))][h] + B_side[d(i,u)=d(i,v)][h]`.
   Groups: `logit[i,c,h] = q_i,h . (Wk' z_g[c])_h / sqrt(32) + B_grp[d(i,c)][h]`. Each softmax is over its own kind
   plus one learned null logit per head (value 0), so a molecule without bonds is safe.
6. `h <- h + DropPath(Wo [attn_bond | attn_group])`, then `h <- h + DropPath(FFN(LN h))` (FFN 256-512-256).
7. Readout `MLP(LN(mean_i h_i))` to the gap.

Parameters: **5,039,169** (arm 2: 5,045,505, FFN 1088). Inside the 2-6 M target; PPGN 2.25 M, SSWL 2.06 M, GPT-T 5.9 M.
Complexity per layer: `O(n (m + n) H d + (m + n) D^2)` with m about n, tokens about 2n, no `n^2 c` or `n^3` tensor
(PPGN is `O(n^3 c)`, GPT-T keeps an `n x n x c` pair state). Measured (`check_model.py`, RTX 5060, batch 128, width 18): peak 435 MiB
(PPGN matmul 927, SSWL 595); permutation error 1.5e-7, padding error 0, finite loss and gradients, no parameter
without gradient, for both arms. Largest padded molecule in the first 256 train rows is 18 atoms; the PPGN/SSWL 500K screens
reported a largest padded size of 20 (memory at the true maximum is unchecked).

Difference from GPT-T: no pair state, no pair-derived attention logits; the n x n objects are fixed tables from the loader: the distance table (both arms) and, in arm 2 only, the fixed
bond-code table `pair_code` that gives bond type as a bias on bonded atom pairs. Neither is updated by the network.
Difference from the closed bond/line-graph routes: bonds are never queried or updated by attention; they are
keys/values, rebuilt from atom states. A group token is a radius-1 typed environment, so carboxyl, amide, amine,
imine and C=C neighbourhoods are distinct primitives without SMARTS or RDKit.

## 5. Two arms and verdict (full table in protocol)

Arm 1 `primitive` vs arm 2 `atom` (same heads, same inputs, bond type kept as a bias), each with an LR-hold branch from
its pass-40 snapshot. **Preregistered principle: a 100K negative is recorded as "limited at 100K", not "architecture
rejected".** Annealing to zero and data limits cannot be separated from a weak mechanism by an endpoint at 100K, and
PPGN/SSWL were misjudged that way before the 500K pair. No absolute 100K number stops the route. Decisions
(`LIMITED_AT_100K`, `INCONCLUSIVE`, `ADVANCE`) read the paired effect E (>= 3 meV, CI below 0), the gain path over
passes 20/40/60, the same effect on the held-LR branches, whether arm 1's held-LR branch keeps falling, and the
hard-union slice (difference-in-differences). The ratio to GPT-T is reported against four cited denominators and never
gates, because no strict GPT-T reference exists for these development rows (protocol, "References"). `failure_mode`
uses only enum values: `confounded_change` (gone, arm 2's wider FFN), `below_gate`, `early_gain_fades`,
`discriminator_missing`. No second seed, no early stop, fixed readings.

Closure shape. `close_experiment_gate.py` resolves one record per experiment directory (`load_experiments` in the vault's
`experiment_ingest.py` reads one `rml_closure/terminal.json` and one verdict per directory). `EXPERIMENT_SPEC` can bind
one trajectory per arm, but nothing requires it and the gate cannot hold two verdicts. So: one `trajectory.json`, one
verdict = E (arm 1 minus arm 2) with the hold branches; arm 2 is the control inside the record and its numbers go in the
decision and attribution, not in a second terminal.

## 6. Cost, risks, checks

Cost (protocol, "Cost"): planned session wall **1.8 h** (plausible 1.3-2.4 h), about 3.6 allocated T4-hours; the Kaggle
quota is billed on the session wall. The hold branches add about 0.5 h. The T4 figure scales local timing by a factor
taken from one other model. Risks, in order:
1. **Underfit**: every standalone non-pair backbone lost to GPT-T by 3-67 meV; C1 may too. It does not stop the route;
   the curves, hold branch and train/dev gap are read before any scale decision.
2. **Overlap with unified-GT/TokenGT-bond**: a reviewer can call it the same family. The defence is the information-flow
   difference and the arm 2 control, not novelty alone.
3. **Hypothesis exposure**: hard classes came from the dev rows. Rule 4 is a consistency check only.
4. **Hard classes may be OLED-irrelevant** (non-aromatic); the gain on arom2 hosts is reported, not gated.
5. Single seed; 3 meV is borrowed from other models' init noise.
6. **Arm 2 capacity sits in its FFN** (512 to 1088) to match parameters (accepted). `gone` may only mean "bond/group keys
   equal a feed-forward twice as wide"; it is therefore `confounded_change`, and no extra arm is added.
7. **Deterministic mode** (`use_deterministic_algorithms(True)`) is on so resume equals an uninterrupted run; its speed cost
   was not isolated.

Tool checks: `platforms/kaggle/push_kernel_with_accelerator.py` exists; `check_logs.py` takes `<owner>/<slug>` as a
positional target. The candidate-stage text is now in `molgap-desktop` (`e12ccb8db` per the coordinator); this branch
was cut earlier and does not carry it. RML needs the derived index rebuilt for a new trajectory (`rml rebuild`; generated).

## 7. Implementation and local rehearsal (RTX 5060, real code path, 100K shards; nothing submitted)

`run.py` is the PPGN/SSWL template loader and trainer with: train rows from the 100K mount (shards 0-1), dev rows from
the 500K mount (shard 10), two manifest hashes, four runs (two arms, two hold branches), centered target, per-pass seeds,
`use_deterministic_algorithms(True)`, dual-T4 launcher, pause/resume. `build.py` writes one kernel (`a`, account
`kaseichou`, both datasets as sources), refuses a dirty tree, records HEAD and the `kernel.py` SHA-256 in `receipts/`.
`analyze.py` applies protocol rules 1-4 and verifies the frozen slice hash before issuing a slice-based decision.
The initial rehearsal used the 100K mount's development shard before the pinned 500K shard was available locally:
- All four runs, 6 passes, 4,096-row view: finite; hold branches branch at pass 4.
- Dual-process split on the one local GPU, whole process tree hard-killed in the third pass of `primitive` and the fifth
  of `atom`, restarted: per-pass dev MAE and pass-6 predictions identical to the single-process run, max difference
  0.0 for all four runs.
- Pause: with a 0 s wall limit `primitive` wrote `PAUSED.json` after pass 1 and exited 0; the resumed run reproduced the
  uninterrupted `primitive_hold` curve exactly.
- One real full pass (100,000 train rows, 50,000 dev rows): `primitive` 45.0 s, `atom` 31.8 s, peak reserved 808 / 692 MiB.
- `analyze.py` was run on the rehearsal output and on synthetic predictions (slice path); labels are mechanical, the
  rehearsal numbers carry no science.
- The Codex audit obtained the pinned 500K development shard from `kaseichou` and reran the checks on the designated
  cohort. The current trainer requires both pinned manifest hashes, including in rehearsals. It accepts the owner-qualified
  Kaggle mount or the legacy flat path. Runtime T4 allocation and the mount layout will be confirmed at first execution.

Training uses FP32 CUDA graphs for common shapes. `atom` captures forward and backward at the exact batch and atom
width. `primitive` also keys on the exact bond-token width and captures the dense portion of each layer. The edge
GEMMs and scatter use the original edge count, since even masked edge padding changed FP32 gradients on real batches.
Both paths draw DropPath samples eagerly in the original order and update AdamW and EMA eagerly. Rare shapes use
eager training. Pass `--no-cuda-graph` to run every batch eagerly.

## Next steps

Pi will cold-audit the Codex commit and rebuilt package before any submission. Build with
`build.py <empty dir outside the repo> a --account kaseichou`. After review and explicit authorization, use
`platforms/kaggle/push_kernel_with_accelerator.py --package <dir>
--credentials <kaseichou kaggle.json> --accelerator NvidiaTeslaT4 --response-output receipts/<file>.json` (no
`--release-report`); commit the receipts; retrieve with `retrieve_family_outputs.py --kernel owner/slug`; run `analyze.py`.

## Monitoring notes

- `summary.json` marks a completed arm. `PAUSED.json` records the pass committed before a wall-limit pause.
- A resume kernel opens the prior output named in its package, requires each base arm's checkpoint, and logs the next
  pass for each unfinished arm. A hold branch can start from its own base's pass-40 snapshot.
- A healthy start logs two Tesla T4 UUIDs with one arm chain per GPU, followed by a `data_ready` event and the first
  pass recorded by each worker.
- The 13.4 h Kaggle2 balance in `protocol.md` is a recorded value, not a measurement; read the quota before submitting.
