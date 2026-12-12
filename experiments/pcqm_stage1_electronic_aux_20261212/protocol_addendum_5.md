# Addendum 5 (written 2026-12-12 afternoon, before any training): auxiliary-loss front half, front-only screen

Mechanism left untested by the closed routes: xtb labels as a training-time auxiliary loss that may improve the
front half's own representation (distance quality), with no electronic output handed on.
Priors: DFT-distance aux -3.7 meV at 100K, -0.14 at 500K; chemical aux -1.4..-2.4; so a null is the expectation.

## Design (250K rows, front only; the cheapest informative level)
- Same recipe as the accepted M1 (Stage-1 engine, 60 passes, batch 256, lr 1e-3, seed 42), train rows [0, 250000),
  dev [500000, 550000) for scoring only, no tail/valid/test.
- Aux arm: M1 + heads on the final pair stream (per-atom: group charge, atom charge, sqrt HOMO weight, sqrt LUMO weight;
  per-bond: Wiberg order on heavy-heavy bonds; graph token: 8 molecule scalars). All targets standardised, L1.
  Loss = distance CE (molecule mean) + 1.0 * mean(node, bond, graph aux losses). One weight, fixed here, no sweep.
- Control: the other session's finished 250K base front (`.../local/n250k/base/final_ema.pt`, same recipe, read only).
  It is only read after that session's chain has released the file; if its recipe cannot be confirmed identical,
  a control is trained with aux weight 0 in my own trainer.
- GPU: start only when `nvidia-smi` shows the other session's jobs finished or under 50% utilisation; cap VRAM 7 GB.

## Scoring (`score_front.py`, dev 50K, K=1, final EMA, no checkpoint picking)
lt8 median-readout distance MAE per molecule (pairs with true distance < 8 A), paired molecule bootstrap, 2000 draws;
also the Stage-1 dev metrics the engine logs.
GATE (front): aux vs control improves lt8 median MAE by >= 2% (about 0.0039 A) with the CI entirely below 0.
PASS -> design a matched back-half (C1) test of the gap. FAIL -> close: auxiliary xtb supervision does not even
improve distances at this scale, so no gap path through it.
Also reported, not gating: dev R^2 of the aux heads (are the electronic labels learnable from 2D at all).
