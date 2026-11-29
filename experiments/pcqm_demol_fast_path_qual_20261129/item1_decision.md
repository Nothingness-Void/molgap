# DeMol-CIN Item 1 qualification

**FALLBACK_TO_DETERMINISTIC_FAST_BASELINE for the full-scale run.** G and NG cleared the 1.5× timing gate. The same-seed development MAE gate is pending, so the Kaggle3 deterministic fast baseline remains the qualified path.

The RTX 5060 runs used torch 2.7.1+cu128, FP32 with TF32 disabled, batch 128, DropPath 0.10, capped rings and seed 42. The frozen recipe loaded only the first 100,000 training rows. Each arm ran twice in S/N/G/NG order. To stay within the 15-minute window after the first idle check timed out, each repeat used 100 warm-up and 350 timed batches. Timing covered collation, transfer, training, optimizer and EMA updates with the recipe’s finite-check cadence. P50 uses CUDA stream intervals. The mean uses synchronized elapsed wall time, and the speedup uses the median of the two run means.

| Arm | Warm p50 s/step | Warm mean s/step | Speedup vs S | Peak reserved MiB | Finite |
| --- | ---: | ---: | ---: | ---: | --- |
| S, deterministic eager | 0.108464560 | 0.114680593 | 1.000000× | 1132 | Yes |
| N, deterministic-off eager | 0.095318632 | 0.101870815 | 1.125745× | 1042 | Yes |
| G, deterministic full-step CUDA Graph | 0.059901944 | 0.061107247 | 1.876710× | 1156 | Yes |
| NG, deterministic-off full-step CUDA Graph | 0.048638720 | 0.050040719 | 2.291745× | 1310 | Yes |

Pre-run median system CPU was 18.9–24.2%. GPU utilization before each arm peaked at 14%. During timing the maximum sampled external load on any 3D or compute GPU engine was 13.42%. The benchmark process used at least 85.93% of the capacity on its four pinned logical CPUs, bounding other CPU time on those CPUs to 14.07%. System-wide CPU usage during timing peaked at 61.3% with the benchmark and desktop apps active.

Each graph arm completed 900 replays across its two timing repeats. Both also passed a replay → naturally over-cap batch → 127-row batch → replay test. The over-cap batch had 224 rings against a cap of 222. Each graph arm made two eager fallbacks, returned finite losses and advanced the optimizer and EMA exactly four times.

The fastest parity comparison requires three 2,343-step runs (S, NG, NG repeat) and three development evaluations. The measured timing projects 503 seconds for training steps alone and about 11 minutes with three local input builds, before development scoring. The remaining time was shorter than the training estimate. The development data stayed unopened.

Full-precision timing and collection settings are in `D:/molgap-scratch/demol_full_scale_20261129/item1_timing.json`. The local harness is `item1_timing.py`, invoked through `platforms/local/run.py` with `--deadline <unix-seconds> --steps 450`. The GPU samples are retained as `item1_gpu_telemetry.jsonl`, with one Windows GPU Engine utilization snapshot every few seconds. Run the harness with `--summarize item1_gpu_telemetry.jsonl --ragged-check item1_ragged.json` to regenerate the gate.
