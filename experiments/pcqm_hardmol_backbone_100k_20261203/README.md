# Hard-molecule backbone, 100K: evidence review and design (nothing trained or submitted)

[protocol.md](protocol.md) owns the rules, thresholds and cost. This page owns the evidence review, the mechanism and
the open questions. Candidate stage: only this directory is new; no shared trainer, verifier, test or doc changed.

## Files

| File | Role |
|---|---|
| `models.py` | The two arms (`primitive`, `atom`); the only model code |
| `check_model.py` | Shape, permutation, padding, parameter and timing check on real train rows; forward and backward only, no optimizer step |
| `repro_hard_points.py`, `evidence/hard_points_repro.json` | Own re-derivation of the hard classes from `table_70k.csv` (rows 500,000-569,999 only) |
| `slice_membership.json` | Frozen label-free slice flags for the 50,000 development rows (SHA-256 in protocol) |
| `trajectory.json`, `costs/` | One prospective record for this experiment (arm 2 is its control) |

Not written: `run.py`, `build.py`, `analyze.py`. They are mechanical edits of
`experiments/pcqm_ppgn_sswl_500k_20261203/` (see "Next steps").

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
| PPGN / SSWL (independent backbones) | `T-pcqm-ppgn-500k-20261203-s42` NEG (E +0.152, `STOP`); `T-pcqm-sswl-500k-20261203-s42` INCONCLUSIVE (E -3.337) (`experiments/pcqm_ppgn_sswl_500k_20261203/decision.md`) | closed | PPGN `lost_at_scale` | Context: independent dense-pair backbones trailed GPT-T at 100K (r 1.170, 1.215) |

`rml levers` on families `pcqm-k1-init-noise-100k` and the GPT-T 500K init-noise family gave the noise floor (protocol).
Result of the sweep: no closed trajectory tests atoms attending to typed bond and radius-1 group tokens as keys and
values in a pair-state-free backbone. The 100K record shows that every standalone non-pair backbone lost 14-67 meV
(GRIT, GECO, unified-GT, TokenGT) or 3 meV (GPS++). That is the main risk, so protocol rule 2 sets an absolute bar.

## 2. Hard points: what a re-derivation on non-protected rows says

Rows 500,000-569,999 only (70,000; 69,999 sanitized). Own strata (size, rings, aromatic rings, rotatable bonds, gap
bin) and own estimator, not the earlier `s2_match.py`. Matched difference in P1 2D error, meV (earlier summary in
brackets): no aromatic ring +59.8 (+63.2); acyclic +28.0 (+31.9); ring >= 7 +34.7 (+34.8); stereo C=C +20.9 (+20.8);
imine/azo +11.4 (+12.1); secondary amine +11.1 (+10.1); carboxylic acid +56.4 (+56.2); tertiary amine +21.2 (+21.9).
**Reproduced.** The no-aromatic-ring effect holds when the gap bin is refined: 59.8 (6 bins), 54.8 (24), 52.7 (60), so
it is not only label spread. Union of the four structural classes: 36 % of rows, 49 % of absolute error (MAE 140.7 vs 83.2).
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

Difference from GPT-T: no pair state, no pair-derived attention logits; the only n x n object is a fixed distance table.
Difference from the closed bond/line-graph routes: bonds are never queried or updated by attention; they are
keys/values, rebuilt from atom states. A group token is a radius-1 typed environment, so carboxyl, amide, amine,
imine and C=C neighbourhoods are distinct primitives without SMARTS or RDKit.

## 5. Two arms and verdict (full table in protocol)

Arm 1 `primitive` vs arm 2 `atom` (same heads, same inputs, bond type kept as a bias). Gates: effect E >= 3 meV with
CI below 0; absolute bar `r <= 1.10` against the aligned GPT-T 156.090 meV; the gain must not fade across passes
20/40/60; and the gain must sit on the hard union (difference-in-differences with CI). `ADVANCE` only if all hold.
Reference: no retraining, existing aligned numbers (protocol). No second seed, no early stop, fixed pass-60 EMA.

## 6. Cost, risks, checks

Cost: planned session wall 0.85 h (0.6-1.4 h), about 1.7 allocated T4-hours (ledger `device_hours`; the Kaggle quota is billed on the 0.85 h session wall), from a local-GPU timing ratio against two accepted T4 runs. Risks, in order:
1. **Underfit**: every standalone non-pair backbone lost to GPT-T by 3-67 meV; C1 may too. `severe` ends it cheaply.
2. **Overlap with unified-GT/TokenGT-bond**: a reviewer can call it the same family. The defence is the information-flow
   difference and the arm 2 control, not novelty alone.
3. **Hypothesis exposure**: hard classes came from the dev rows. R4 is a consistency check only.
4. **Hard classes may be OLED-irrelevant** (non-aromatic); the gain on arom2 hosts is reported, not gated.
5. Single seed; 3 meV is borrowed from other models' init noise.
6. **Arm 2 capacity sits in its FFN** (512 to 1088) to match parameters. A `gone` result could mean "the specialisation equals a 2x wider FFN". Whether this matching is acceptable is a question for the user.

Tool checks: `platforms/kaggle/push_kernel_with_accelerator.py` exists; `check_logs.py` takes `<owner>/<slug>` as a
positional target (verified from `--help`), so a direct-push kernel can be watched by slug. The candidate-stage text
(three stages, direct push, build receipt) exists only on the unmerged `codex/infra/candidate-no-infra-20261203`
(`29d1b10cb`), not in `molgap-desktop`'s quickstart. RML needs the derived index rebuilt for a new trajectory
(`rml rebuild` writes `research_memory/derived/`; that is generated output, not a hand edit).

## Next steps (not done)

1. User answers the questions in the report. 2. Write `run.py` (template loader with a 100K train mount, dev from the
500K mount, per-pass seeds, both arms on two GPUs, no hold), `build.py` (receipt), `analyze.py` (rules 1-4). 3. Local
rehearsal. 4. Opus pre-submit review. 5. Submit by the direct path. 6. Close with arm 2 `CLOSED` and arm 1 the gate result.
