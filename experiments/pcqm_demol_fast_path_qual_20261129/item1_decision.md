# DeMol-CIN Item 1 qualification

**Retain S, the deterministic eager baseline.**

The RTX 5060 runs used torch 2.7.1+cu128, FP32 with TF32 disabled, batch 128, DropPath 0.10, capped rings and seed 42. The frozen recipe loaded only the first 100,000 training rows. Each arm ran twice in S/N/G/NG order. To stay within the 15-minute window after the first idle check timed out, each repeat used 100 warm-up and 350 timed batches. Timing covered collation, transfer, training, optimizer and EMA updates with the recipe’s finite-check cadence. P50 uses CUDA stream intervals. The mean uses synchronized elapsed wall time, and the speedup uses the median of the two run means.

| Arm | Warm p50 s/step | Warm mean s/step | Speedup vs S | Peak reserved MiB | Finite |
| --- | ---: | ---: | ---: | ---: | --- |
| S, deterministic eager | 0.108464560 | 0.114680593 | 1.000000× | 1132 | Yes |
| N, deterministic-off eager | 0.095318632 | 0.101870815 | 1.125745× | 1042 | Yes |
| G, deterministic full-step CUDA Graph | 0.059901944 | 0.061107247 | 1.876710× | 1156 | Yes |
| NG, deterministic-off full-step CUDA Graph | 0.048638720 | 0.050040719 | 2.291745× | 1310 | Yes |

Pre-run median system CPU was 18.9–24.2%. GPU utilization before each arm peaked at 14%. During timing the maximum sampled external load on any 3D or compute GPU engine was 13.42%. The benchmark process used at least 85.93% of the capacity on its four pinned logical CPUs, bounding other CPU time on those CPUs to 14.07%. System-wide CPU usage during timing peaked at 61.3% with the benchmark and desktop apps active.

Each graph arm completed 900 replays across its two timing repeats. Both also passed a replay → naturally over-cap batch → 127-row batch → replay test. The over-cap batch had 224 rings against a cap of 222. Each graph arm made two eager fallbacks, returned finite losses and advanced the optimizer and EMA exactly four times.

## Same-seed development parity

Each endpoint used seed 42, 100,000 training rows, 2,343 optimizer updates over three passes, and the final 0.999 EMA. The local geometry file listed by the development manifest was absent. All endpoints were scored in deterministic FP32 on the SHA256-verified topology shard for the same 50,000 source rows (500,000–549,999). S was scored from the final EMA saved before the scorer encountered the missing file.

| Arm | Development MAE (meV) | Δ vs S (meV) | Finite | Absolute 0.5 meV gate |
| --- | ---: | ---: | --- | --- |
| S | 300.0963392496109 | — | Yes | Reference |
| NG | 313.8423103237152 | 13.745971074104318 | Yes | FAIL |
| G | 297.99044855117796 | -2.1058906984329155 | Yes | FAIL |

NG had a paired 95% bootstrap interval of [12.899482, 14.545653] meV for the difference from S. G had a paired 95% bootstrap interval of [-3.172698, -1.060484] meV for the difference from S. The bootstrap used 2,000 draws with seed 42. A candidate was repeated only after its initial comparison cleared the absolute gate.

The machine-readable result is `D:/molgap-scratch/demol_full_scale_20261129/item1_parity.json` (SHA256 `a50f864bd31d49c894364f192448ce28f8d2fcda4b2c761d6d4d7584c6dca974`). The `item1_parity.py` harness runs through `platforms/local/run.py` with a Unix deadline and the fixed topology manifest.

## Timing evidence

Full-precision timing and collection settings are in `D:/molgap-scratch/demol_full_scale_20261129/item1_timing.json`. The local harness is `item1_timing.py`, invoked through `platforms/local/run.py` with `--deadline <unix-seconds> --steps 450`. The GPU samples are retained as `item1_gpu_telemetry.jsonl`, with one Windows GPU Engine utilization snapshot every few seconds. Run the harness with `--summarize item1_gpu_telemetry.jsonl --ragged-check item1_ragged.json` to regenerate the gate.
