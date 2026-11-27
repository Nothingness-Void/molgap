# Unified Token GT 100K protocol

Desktop-owned Track B screen for `pcqm-unified-graph-gt-100k-20261128-s42`
(`v1`), declared 2026-11-28 JST. One paired Kaggle2 job on `kaseichou`,
with one Tesla T4 per arm.

## Question and arms

Does unified attention over heavy atoms, bonds and rings improve selected EMA
0.999 development Gap MAE relative to BondLocal+PairNorm GPTrans-T under the
same 100K recipe and exposure?

- `pair_update_norm` inherits GPTrans-T BondLocal+PairNorm initialized from
  the pinned `gptrans.pt` artifact.
- `unified_graph_gt` is a standalone backbone initialized from seed 42 by
  the shared trainer. The common initialization reference binds the run and
  supplies the control's weights. The candidate starts with its own weights.

## Candidate

The design adapts the four token types and dual feed-forward layers of the
Molecular Transformer in [Darabi et al., §3](https://arxiv.org/html/2211.11035#S3).
The inputs are the existing OGB atom9 and bond3 tensors and edge indices.
Ring tokens represent the distinct size-3–8 cycles obtained by closing the
shortest alternate paths of each heavy-atom bond. The addon consumes neither
SMILES nor geometry and uses no molecule-size cap.

Eight FP32 pre-LN blocks use width 256 and eight attention heads. A shared
learned per-head relation bias covers self, virtual, bonded atom pairs,
atom–bond, bond–bond, atom/bond–ring and ring–ring incidence, and non-adjacent
pairs. Non-adjacent pairs start at −0.5. Each block routes virtual and atom
tokens through one 640-wide FFN and bond and ring tokens through another.
LayerNorm and a two-layer MLP read out the concatenated virtual state and
masked atom and bond means. The analytical size is approximately 7.62M
parameters. The reference protocol reports 5.87M for the control, so this is
a matched-exposure comparison with different model capacities.

Training topology is precomputed in memory. Raw development batches use
the same tokenizer and batched padding path.

## Frozen recipe and interpretation

Both arms use the same pinned fixed 100K training and 50K internal development
rows, target binding, normalized Gap L1, seed 42 and FP32 execution with TF32
disabled. The shared recipe uses batch 128, 46,860 updates across 60 passes,
AdamW at 1e-3 with weight decay 0.05, four warmup passes, cosine decay to 1e-6,
gradient clip 1.0, EMA 0.999 and auxiliary EMA 0.9999. Protected roles are
outside this screen. The notebook and allocation wall ceilings are 18,000 s
with a 180 s cleanup reserve and a 10 T4-hour ceiling.

The effect is candidate minus same-job control MAE in meV, with a 95% interval
from 2,000 paired row bootstrap draws. Nominate for separate review only if
the accepted comparison gives an effect of −4.6 meV or better and the interval
upper bound is below zero. Otherwise close this screen. Record actual exposure,
paired MAE, uncertainty and measured cost. A run without matched exposure or
valid paired evidence is inconclusive. Any repeat or scale-up requires a
separate decision.
