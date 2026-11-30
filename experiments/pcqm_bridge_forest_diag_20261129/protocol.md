# Bridge-forest two-sweep message passing: CPU structure diagnostic, 2026-11-29

Track B, local CPU only. No training, no GPU, no submission, no remote job.
Candidate under test (pasted, unverified): keep all chemical bonds; inside a local
encoder, compare two directed sweeps (leaf to root, then root to leaf) along the
forest of bridge (cut) edges against same-capacity, same-time full-bond message passing.

## Prior-attempt review (RML CLI unreliable in this checkout; fallback used)
`rml lookup --mechanism/--term` returned no cards for any term and `rml status`
showed 0 trajectories, although `research_memory/derived/trajectory_index.json`
(258,795 bytes) exists. Fallback: family pages under `research_memory/derived/families/`,
the trajectory index, and a grep of `experiments/`.

- No trajectory, family page or experiment mentions cut edges, block-cut trees,
  biconnected components, two-sweep or tree message passing. Hits for "bridge" are
  unrelated: `TB-gptrans-t-500k-bridge` (a 500K scale bridge), "pair bridge" and
  "V4/V5 bridge" (evidence bridges). Not a duplicate.
- Nested subgraph (closest local-structure relative):
  `experiments/pcqm_k1_nested_subgraph_100k_20261113/decision.md`: K1, **100K**
  screen, dev rows 100000..149999, paired delta -2.031 meV, CI [-2.675, -1.405],
  gate -3.0 meV, `NEGATIVE_UNDER_CONTRACT` / `below_gate`. Verified.
- Fused-ring position screen: `experiments/pcqm_demol_fused_position_diag_20261127/`,
  `NO_TRAIN`: 0 matched groups against 20 required (coverage.json); 1 straight and
  1 bent molecule qualified under its rules. Verified in those words.
- Related closed: `pcqm_k1_nb_topa_500k_20261118` (non-backtracking directed bond flow
  plus Top-A transport on all bonds, 500K, `STOP_FOR_COST`, +1.576 meV at pass 36,
  not bridge-specific), `pcqm_k1_line_graph_bond_500k_20261118` (+3.144 meV),
  `pcqm_demol_shared_bond_rings_100k_20261126`, `pcqm_demol_ring_identity_100k_20261125`,
  `pcqm_k1_hop_shell_100k`, `pcqm_gptrans_multihop_edge_20261112`.
- Conclusion: not a repeat and not closed by a prior record. A cheap structural
  falsifier is justified before any training screen.

## Rows and roles
Official train rows 0..499,999 (the 500K training view) and dev rows 500000..549999.
The CSV reader stops after idx 549999. No tail (3,250,000+), official valid or test row
is parsed. Dev prediction files of four existing experts are read (dev role,
`dev_500k: metric_computed`); no weights or choices are fitted on them.

## Definitions (frozen)
- Graph: RDKit heavy-atom graph from `Chem.MolFromSmiles` (default sanitize). Failures
  are counted. A SMILES with '.' has several fragments; each is processed alone.
- Bridge: edge whose removal disconnects its fragment. Computed with our own Tarjan
  low-link pass and compared with `not bond.IsInRing()` on every molecule
  (mismatch count reported; expected 0).
- Bridge forest: atoms as nodes, bridge edges only. Nontrivial components have >= 1 edge.
- Canonical root of a component: a center of the tree (one or two); ties by lowest
  `Chem.CanonicalRankAtoms(breakTies=False)` rank, then lowest index.
  Depth = eccentricity of the root. Diameter = longest path in edges.
- Bridge tree: 2-edge-connected components contracted to nodes (ring systems and lone
  non-ring atoms), bridges as edges. `bt_diam` = its diameter in node hops.
- Bridge side type: removing a bridge leaves two sides. A side "has a ring" if it holds
  a 2-edge-connected component of >= 3 atoms. Linker: both sides have a ring. Pendant:
  exactly one. Acyclic: neither.
- Molecule class (exclusive, in order): ring-free (every bond a bridge, >= 1 bond);
  ring-containing with no bridge; ring-containing with >= 1 linker bridge;
  ring-containing with pendant bridges only.
- Full-graph diameter `graph_diam`: longest shortest path in atom hops (max over fragments).
- K1 depth L = 9 (`EDGE_STATE_BASE_LAYERS` in `src/molgap/common/spec.py`). One hop
  per local layer is assumed; sensitivities L = 2 and 4 are reported only.

## Statistics (computed on train 0..499,999 and dev 500000..549999, separately)
S1. Bridge count per molecule: mean, median, p90, p99, max, histogram.
S2. Share of molecules with >= 1 bridge; shares in the four exclusive classes; share of
    all bonds that are bridges (all molecules and ring-containing only).
S3. Forest components per molecule; component size (atoms) and depth distributions;
    forest diameter per molecule (max over components): share > 2, > 4, > 9;
    `bt_diam` and `graph_diam` distributions and shares > 9.
S4. Invariance, random sample of 4,000 rows of 0..499,999 (seed 7):
    (a) structural: for 3 random atom permutations, the canonical signature (bridge
    count, sorted rank pairs of bridges, sorted component rank tuples, sorted
    (rank, depth) pairs) equals the original. (b) numeric, fixed random float64
    weights, atom features from a table indexed by canonical rank, pooled (mean over
    atoms) output: formulation F1 = directed-edge messages that exclude the reverse
    edge (m_u->v = tanh(A x_u + B sum of m_w->u, w != v), node output
    tanh(C x_v + D sum of incoming)), compared with a brute-force recursion, with
    a random non-canonical root, and under permutation. Formulation F2 = node states
    updated in place (up sweep tanh(A x + B sum children), down sweep
    tanh(C h + D h_parent)), same comparisons. Tolerance 1e-9 absolute on pooled
    output. Pooled values are used because per-atom values match only up to automorphism.
S5. Headroom, dev rows. Fusion = equal-weight mean of four named experts E4
    (demol_droppath010_best, demol_no_droppath_best, k1_muon_wd1e5_s42,
    totalbudget_b_16x256; paths as in the tree-view probe). Reported: fusion MAE
    overall (sanity: 93.33 meV as in the tree-view probe) and per subset (ring-free;
    >= 1 bridge; classes; forest diameter > 2, 4, 9): n, share, MAE, ceiling
    share x MAE (the global gain if the subset error went to zero), and required
    relative error drop r(g) = g / (share x MAE) for g = 1.0 and 3.0 meV.
    Arithmetic check of the pasted numbers: 50,000 / ring-free count = subset
    drop needed for 1 meV global; times 4 = required mean absolute prediction change
    of one member of an equal-weight 4-fusion (a mean absolute change, not signed;
    |dMAE_subset| <= mean |d fusion|).
S6. Deficiency, dev rows: mean E4 |error| by forest diameter bin (0, 1-2, 3-4, 5-6,
    7-9, >= 10) and by `n_atoms`. Stratified excess dE = weighted mean over four
    `n_atoms` quartile strata of [mean |err| (forest diameter >= 7) - mean |err|
    (forest diameter <= 4)], weights = stratum size of the >= 7 group (strata with
    fewer than 30 rows in either group are dropped and counted). Post-hoc, descriptive.

## Kill rule (frozen before any computation)
- D1 invariance: any structural mismatch beyond automorphism ties, or F1 deviating
  from brute force by > 1e-9, means an implementation defect: stop, fix, no verdict.
- Reach path: R9 = dev share with forest diameter > 9, MAE9 = E4 MAE on that subset,
  r9 = 3.0 / (R9 x MAE9). Passes iff R9 >= 0.10 and r9 <= 0.10 (a > 10% relative
  error cut from rewiring alone is about 6.5 times the nested-subgraph relative
  gain of 2.031 / 132.5 = 1.5%).
- Deficiency path: passes iff dE >= 10 meV and >= 5% of dev rows have forest
  diameter >= 7.
- Verdict: **KILL (NO_TRAIN)** unless the reach path or the deficiency path passes.
  If one passes: "worth a training screen" (still needs its own frozen protocol,
  same-capacity same-time control and the 3.0 meV gate; no release from this diagnostic).
- Closing with `legacy-terminal` -> `terminal-pipeline`, outcome `NO_TRAIN`.

## Known limits (declared now)
- Structure statistics cannot show that two-sweep helps; they only bound where and
  how much it could act. Same-capacity, same-time comparison needs training.
- Dev rows chose the experts' checkpoints, so E4 dev MAE is optimistic.
- 'L = 9, one hop per layer' is an assumption about K1; global-attention experts
  have no hop limit and are not tested for reach.
- Smoke test before commit: only the first 2,000 train rows were run to debug code.
  Nothing from it is used.
