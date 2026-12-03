# Stage 1B matched 500K

- Train rows `[0, 500000)` and development rows `[500000, 550000)` from the pinned fixed PCQM4Mv2 cohort.
- Frozen P1 final EMA `1a4ee0c38f1a1892211549826cbf9e13f8fba50009f1a95ee6f83ed48c59d068` trained on the identical 500K rows. Extract 2D and official DFT-3D targets on those rows.
- Row 140686 includes an explicit H₂ fragment. Align its official SDF atoms by element, attached hydrogen count and bond order, with lexicographic tie-breaking.
- Q1 requires `e_3d <= 0.150 eV` and `g_3d = e_2d - e_3d > 0`. Take the first 75,000 by descending gain and ascending source row. Report signed net and positive gain coverage.
- Targets use FP16 normalized real-atom mean pools at blocks 2, 4, 6, 8, 10 and 12. Apply the same seed-42 256×128 orthonormal-column matrix to final-block real atoms before normalization. Student heads start as identities and apply the same normalization and fixed atom projection.
- Auxiliary loss uses squared distances averaged over layers, plus aligned atom distances summed per molecule with `1/N²` weights. Normalize the batch sum by batch size times the arm's active fraction (1.0 or 0.15). Add the result to normalized gap L1 with coefficient 0.05.
- Seed-42 pure-2D GPTrans `degree_bond_local_pair_update_norm_ema999`, FP32, batch 256, 60 passes, AdamW (LR 0.001, WD 0.05), 4 warmup passes then cosine, EMA 0.999. Evaluate deterministically with the head-free EMA. Save resumable state every 5 passes.

| Kaggle account | T4 GPU 0 | T4 GPU 1 | Private target rows |
|---|---|---|---|
| nothingnessvoid | teacher 2D CCMD | uniform 3D CCMD | 500,000 per modality |
| kaseichou | scratch | Q1 15% 3D CCMD | 75,000 3D only |

- RTX 5060 FP32 smoke runs two passes on 391 size-stratified training batches from the fixed 500K batch list, with full 50K dev evaluation and minibatch transfers. Project train time to 500K rows, include full dev time, and apply a 2× T4 slowdown relative to RTX plus 300 s startup and 4 s per checkpoint. Release requires common init bytes, finite gradients, bit-identical head-free reload, falling losses, <7 GB smoke reserve and ≤10 h per T4 session.
- Each T4 worker caps PyTorch reserve below 6 GB. The release budget allows 20 T4 device-hours per account.
- Primary endpoints are pass-60 dev MAE differences for uniform 3D vs 2D teacher and Q1 vs scratch within each VM. Report 95% paired row-bootstrap intervals (10,000 samples, seed 42). Report 2D teacher vs scratch across VMs as a secondary single-seed comparison.
