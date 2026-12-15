# Next 500K local experiment: design

Status: design only. Nothing has run. Decided 2026-12-16.

## 1. Recommendation

Run B: one jointly trained C1 pair with negative correlation learning (NCL),
against a jointly trained C1 pair with no NCL term. Reject A.

Why not A (ensemble soft targets on extra unlabeled rows):

- Rows [650000, 3250000) are not unlabeled. They carry true labels. The fair
  control for "student sees 2.6M more molecules with teacher targets" is
  "student sees the same molecules with true labels". That control wins by
  design, so A cannot change a decision.
- A changes data and row identity (RESEARCH_PROTOCOL.md:139, :208). It is no
  longer a 500K screen; it is a data-scaling run in disguise.
- At full scale the only rows without labels are the official valid and test
  inputs and the tail. All three are protected. So A has no full-scale form.
- On the 500K training rows the teachers have memorised (train L1 about 60
  meV, dev about 90). Soft targets there add little. Two closed runs agree:
  K1 fusion distillation at 100K and DFT feature distillation at 500K.

Why not C (do nothing): B is cheap (about 8 GPU hours), needs no approval,
asks a question no run has asked, and its answer decides whether full-scale
budget should go to diverse members. Its prior is low (see section 2), and we
say so up front.

## 2. Design of B

Hypothesis. Members in our ensembles make the same mistakes (residual
correlation 0.784 to 0.992). A penalty that rewards disagreement during
training lowers that correlation enough that the pair mean beats a plain
pair mean, and the pair adds more to the current 4-member ensemble (E4).

Mechanism. Train two C1 models in one loop on the same batches. Each member
i minimises its usual recipe loss minus lambda times the mean squared gap
between its prediction and the pair mean (classic NCL, Liu and Yao 1999; deep
form: Zhang et al., arXiv 1908.09066; Buschjaeger et al., arXiv 2011.02952).
Gap is measured on the normalised target. lambda = 0.25, fixed now. No lambda
sweep: a sweep would select on dev.

Prior. Low. Abe et al. (arXiv 2302.00704, TMLR 2024) report that interventions
that buy diversity at the cost of member accuracy "harm the performance of the
large neural network ensembles most often used in practice". That study is
classification, not regression. Our own evidence also points the same way:
more capacity made a better single model (-1.81 meV) but a slightly worse
ensemble member (+0.174 meV, CI95 [-0.161, 0.456], ensemble_result.json).

Not a duplicate:

- K1 fusion distillation, DFT feature distillation: compress teachers into
  one model. B does the opposite: it trains members to differ.
- Equal-compute 2-member short ensemble (pcqm_k1_short_ensemble_100k):
  averaged independent models after training. B changes the training loss.
- Expert gating (pcqm_expert_oracle_feasibility): picks members per molecule
  after training. B changes the members.
- Expert diversity diagnostics: measured correlation. B acts on it.
- C1 capacity: changed width. B keeps width and recipe.
- A repo search found no prior NCL, diversity-loss, or joint-ensemble run.

Arms (both: C1 control width, recipe of
experiments/pcqm_tgt_stage3_exrbf_500k_20261206/train_config.json, 20 passes,
batch 256, train rows [0, 500000)):

| Arm | Members | Seeds (init) | Batch order seed | Loss |
|---|---|---|---|---|
| J0 (control) | 2, joint loop | 42, 43 | 42 | recipe loss, lambda = 0 |
| JN (treatment) | 2, joint loop | 42, 43 | 42 | recipe loss - 0.25 x NCL term |

J0 is the seed-matched, equal-compute hard-label control. It shares code,
batch order, inits, passes and step count with JN. Only lambda differs. The
existing independent pair c1cap_control_s42/s43 serves as a reference only,
not as the gate control (its batch orders differ).

Scoring. Each arm yields two dev prediction files on rows [501000, 550000).
Pair = equal-weight mean of its two members. Score with the existing
c1cap_ensemble_score.py rule (E4 + pair as one 5th member, equal weights, no
fitting, block bootstrap).

Cost on the RTX 5060 (estimate, from measured control 313-347 s/pass):

- One joint arm: about 2 x 330 s x 20 passes = 3.7 h.
- Two arms: about 7.4 h. Scoring: 4 members x 13-26 s, under 2 min.
- Peak VRAM: about 2 x 1.30 GB allocated, under 3 GB. Fits in 8 GB.
- Total: about 7.5 GPU hours. Runs through platforms/local/gpu_lock.py,
  workers=0, with the usual VRAM and RAM watchdog.

Pre-registered gate (fixed before any run):

- Noise floor: 500K init range 1.33 meV (single model); a 2-member mean
  carries about 1.33 / sqrt(2) = 0.94 meV.
- G1 (pair): MAE(JN pair) - MAE(J0 pair) <= -1.0 meV, and row-block bootstrap
  CI95 upper bound < 0.
- G2 (ensemble): MAE(E4 + JN pair) - MAE(E4 + J0 pair) < 0, and CI95 upper
  bound < 0.
- PASS needs G1 and G2. Then, and only then, one replication with inits
  44/45 and batch seed 44, same gate, before any claim.
- G1 only, or a negative delta whose CI crosses 0: SMALL_OR_NULL; close B.
- Otherwise NEGATIVE_UNDER_CONTRACT; close B.
- Row bootstrap does not measure training noise. The replication covers
  that.

Diagnostic (reported, not gating): dev residual correlation between the two
members in each arm, and each member's single MAE. If JN does not lower the
correlation, the mechanism did not engage, whatever the score.

Stop rule. No early stop on any score (RESEARCH_PROTOCOL.md: no uncalibrated
early-stop policy). Stop only on runtime failure: non-finite loss, the VRAM
or RAM watchdog, or loss divergence (training loss more than 2x its pass-1
value after pass 3). A runtime stop is an infrastructure failure, not a
result; fix and rerun the same arm once.

Rows touched:

- Train: [0, 500000) only.
- Dev scoring: [501000, 550000) only.
- Never: rows >= 3,250,000 (tail), official valid, official test, rows
  [550000, 3250000).

Before training: write a prospective trajectory.json (record_mode =
prospective) with this hypothesis, gate and related closed families.

## 3. What needs user approval

Nothing. B touches no push, no tail, no official valid or test, no IMS,
Colab or Kaggle, no money or accounts, no shutdown, and no gate change. It
can start on its own once the code passes a short local check.

## 4. Facts not verified

1. The C1 recipe's base loss form (L1 or MSE) and whether train_c1_arm.py can
   host two models in one loop. No one has read that code for this design.
   The NCL term must use the normalised target either way.
2. The joint-loop speed. 3.7 h per arm assumes twice the single-model
   313-347 s/pass. Measure on pass 1 before trusting the total.
3. NCL effect sizes in regression. The cited papers were checked at abstract
   level only; no paper gave a number against independent ensembles.
