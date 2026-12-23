# PROGRESS

- 12-19 18:30 JST: protocol, prospective trajectory and label builder committed (7a109c5e0) before any training.
- Labels (`cip_labels.py build`, 80 s, cache `D:/molgap-artifacts/cip-chirality-20261219/cip_labels_550k.npz`, sha256 `c6c5a175...3469`):
  rows [0, 550000), 7,692,394 atoms. 261,260 molecules (47.5%) carry an RDKit tag (197,387 CW + 235,350 CCW atoms; CHI_OTHER 0).
  CIP slots: R/r 222,185 atoms, S/s 209,757 atoms; 261,137 molecules have a CIP label. 795 tagged atoms (123 molecules) get no CIP label
  (kept at slot 0); no atom has a CIP label without a tag. 14,449 labels are pseudo-asymmetric r/s. 10 rows (51128, 142541, 155174-155176,
  155180, 155181, 193600, 411357, 505556) do not sanitize in RDKit 2025.03.5; their tags still match the shards, they get CIP 0.
  Tag vs CIP are independent: CW is R in 47.5%, CCW is R in 54.8% of atoms.
- Permutation test (`cip_labels.py perm`, 2,000 random molecules, 1 random SMILES rewrite each): CIP identical 2000/2000 molecules
  (0 of 27,930 atoms differ); 49.6% of tagged atoms change their tag; 594 of 959 chiral molecules have at least one tag change.
  `evidence/check_cip.json`: 200 chiral molecules through OGB `smiles2graph` and a rewrite: raw tags differ in 124 molecules, the CIP swap in 0;
  the other 8 feature columns never differ.
- `check_cip.py`: full M1 (backbone + head) from the polar seeded builder equals the family constructor with seed 42 tensor for tensor; 5,883,745
  parameters, same keys and shapes as the control front checkpoint. Train and dev cohorts: every shard tag equals the SMILES tag, atom counts equal;
  390,853 of 391,602 tagged train atoms and 41,089 of 41,135 dev atoms carry a CIP label; 210,116 train and 22,839 dev atoms change slot value.
- Smoke (`smoke_cip.py`, job 1219-191143-cip-chirality-smoke, 20,000 rows, 3 passes per stage): front pause (exit 2) -> resume (0), C1 pause -> resume,
  `k1_single` present, `frozen_m1_unchanged` true, peak VRAM 2.23 GB, RSS 2.75 GB. Not a result (`evidence/smoke_cip.json`).
- `score_cip.py --selftest` (job 1219-191520-cip-chirality-score-self): control against itself -> delta 0, NULL; errors x0.97 -> PROMOTE_FOR_REPLICATION;
  x1.03 -> WORSE; harness: control C1 91.490 on the gate rows, control front on tags reproduces gate1 mae_all 0.214631.
  `evidence/score_selftest_STANDIN.json` is marked `standin` and carries no verdict.
- 12-19 19:17 JST: full chain queued as one local_sched GPU job `1219-191657-cip-chirality-s42` (front 35 passes, then C1 20 passes; wall cap 480 min,
  retries 1, est 200 min; out `D:/molgap-artifacts/cip-chirality-20261219/run_s42`; log `D:/molgap-artifacts/sched/logs/1219-191657-cip-chirality-s42.log`).
  Pass 1 of the front: dev_ce_pair 1.2994 (control 1.2991), train CE 1.5212 (control 1.5214), 180 s (control 183 s), card 3.7 GB.
  Resumable: rerun the same command (finished stages are skipped; each stage resumes from its pass checkpoint).
- To score after the job is DONE (front part needs the GPU, so queue it):
  `python platforms/local/local_sched.py submit --label cip-chirality-score --gpu --cpus 2 --est-min 8 -- <venv python> -u experiments/pcqm_cip_chirality_500k_20261219/score_cip.py --run D:/molgap-artifacts/cip-chirality-20261219/run_s42 --out experiments/pcqm_cip_chirality_500k_20261219/result.json`
  (C1 only, CPU: add `--skip-front`).
- 12-20 03:30 JST: scored (job 1220-030158-cip-chirality-score): verdict NULL by the frozen rule (C1 dev K=1 91.102 vs control 91.490, paired -0.389 [-1.13, +0.288]; chiral-marked -0.493 [-1.431, +0.343]; non-chiral -0.254 [-1.133, +0.503]). decision.md written.
- 12-20 RML registered after the run (NEGATIVE_UNDER_CONTRACT, below_gate, T-pcqm-cip-chirality-500k-20261219): closure_in/, rml_closure/, rml/rml_finalized/, evidence_tracked/result_snapshot.json. The prospective record already existed, so `rml plan` and a policy file were not needed. Chain wall 3.219 h; all four jobs 3.290 h.
