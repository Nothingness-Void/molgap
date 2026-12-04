# Mechanical attribution

| Field | Finding |
|---|---|
| RML failure mode | `below_gate` (`data_limited`, supported by preregistered train-fit check on `sswl_m`). |
| Matched exposure | Fixed 500K train rows `[0, 500000)`, dev rows `[500000, 550000)`, FP32, seed 42, batch 128, peak LR 0.001, 4-pass warmup + cosine to 0, EMA 0.999, DropPath 0.10, 60 passes plus 20-pass held-LR branches from pass 40. |
| Train-fit attribution | Preregistered eval-mode EMA train MAE on `[0, 50000)` at pass 60: small SSWL 96.64 meV; `sswl_m` **88.049 meV** (`−8.59` meV, `<= 93.64` meV threshold -> `data_limited`, `status: supported`); `sswl_x` **80.904 meV** (`−15.74` meV, dev−train gap +28.678 meV). |
| Capacity vs annealing | Both `sswl_m` (`C40 = −3.724`, `CH = −4.135`) and `sswl_x` (`C40 = −8.455`, `CH = −6.949`) met `capacity_visible_without_annealing`. Cosine annealing still added +1.729 meV (`sswl_m`) and +2.172 meV (`sswl_x`) over held-LR controls. |
| Infra incident (separated) | Slots `-a` and `-b` suffered a host RAM leak (~506 MiB/pass) from unguarded `torch._foreach_lerp_` EMA updates. Fixing with `torch.no_grad()` produced bit-exact FP32 equivalence (`0.0` diff) and flat RSS (0.125 / 0.094 MiB) in `-c`, so the final science metrics are unconfounded. |
| Disposition | Close as `STOP` (`NEGATIVE_UNDER_CONTRACT`) per `sswl_m` primary gate. Retain `sswl_x` (`INCONCLUSIVE`, 109.581 meV, `−1.056` meV 50:50 blend with GPT-T) as a recorded descriptive signal only; any 3.25M full-scale SSWL follow-up requires explicit user authority. |
