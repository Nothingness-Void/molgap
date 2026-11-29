# Expert diversity diagnostics (2026-11-29)

Pointer note, not an RML trajectory. Nothing here is a model result, a gate, or
evidence for adoption. All numbers are descriptive and use development rows
only (rows 500000..549999). Checkpoints were chosen on those rows, so expert
MAE is optimistic. Tail, official valid and test were not read.

## Questions
1. How alike are the errors of the 44 graph experts at 500K scale? (Is there room for a fusion?)
2. Do experts differ by molecule category, so that a category rule could pick the best expert?
3. Which graph families that differ in mechanism are new, plausible and cheap to screen?
4. Is a tree model on RDKit descriptors and Morgan counts a "different view"? (The closed probe is
   [pcqm_tree_view_corr_probe_20261129](../pcqm_tree_view_corr_probe_20261129/decision.md).)

## Key numbers
Residual correlation (signed residual, 44 experts, 50,000 dev rows):
- Pair correlation: min 0.784, median 0.871, max 0.992.
- Family means: GPT-T x GPT-T 0.912, DeMol x DeMol 0.925, K1 x K1 0.878,
  DeMol x GPT-T 0.889, DeMol x K1 0.862, GPT-T x K1 0.864, Cutlass/GRIT x others 0.81-0.83.
- Three K1 arms have byte-identical predictions and count once.

Category selection (10 representatives; categories: rings, heavy atoms, rotatable bonds, chain length, gap tercile, combined):
- Two-fold cross-validated selection by category: 97.3 to 98.5 meV.
- Best single expert (DeMol droppath 0.10): 97.43 meV.
- Equal-weight mean of 4 experts: 93.33 meV (the oracle pick inside categories is 97.0 to 97.4 meV).
- So picking one expert per category did not beat the best single expert, and equal-weight averaging did.
- Dev rows hold at most about 19 heavy atoms; nothing about large molecules can be tested here.

Tree-view probe (closed separately): mean residual r 0.466 against the 44 experts, but the tree's
dev MAE is 205.77 meV (about 2x the experts), so low correlation and weak model cannot be told apart.
Equal-weight sets that contain the tree did worse than the same-size expert-only sets.

Survey shortlist (read-only, 6 items; paper claims are labelled VERIFIED-FROM-PAPER or UNVERIFIED in the source file):
R1 retrieval label memory (frozen backbone plus nearest-neighbor label adapter), R2 3D-teacher feature
distillation into a 2D student, R3 conjugated pi-system cells inside DeMol-CIN, R4 bag of ring-deleted
subgraphs, R5 hierarchical junction-tree pass as a GPT-T add-on, R6 graph state-space model
(last, probably fails the strength floor). Stand-alone new backbones screened earlier lost to the
GPT-T control by +11 to +65 meV, so a candidate must also be near the control in strength.
OGB rules finding (reported at review time, not quoted in the survey file): inference-time use of
training labels (R1) is "not stated" in the OGB rules and has not been approved. R1 stays unrun until a
ruling exists; it also conflicts with the train = inference input rule.

## Where the data and scripts are (outside Git)
| Diagnostic | Folder | Contents |
|---|---|---|
| Residual correlation | `D:/molgap-artifacts/expert_corr_dev_20261129/` | `expert_corr_dev.py`, `corr_matrix.csv`, `headroom.json`, `README.md` |
| Category profile | `D:/molgap-artifacts/expert_category_profile_20261129/` | `expert_category_profile.py`, `category_mae.csv`, `family_mae.csv`, `family_contrasts.csv`, `cv_selection.json`, `README.md` |
| Survey | `D:/molgap-artifacts/diverse_graph_models_survey_20261129/` | `survey.md` |
| Tree-view probe | `experiments/pcqm_tree_view_corr_probe_20261129/` (in Git) | script, protocol, decision, results |

## Rules for reuse
- Descriptive and dev-only. Do not use these numbers as a gate, a promotion argument or a selection step.
- Any ensemble or category rule built from them must declare members and weights before one tail read.
- Closed RML families stay closed; this note releases no experiment.
