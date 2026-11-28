# DeMol T4 benchmark

The private kernel targets `kaseichou/demol-500k-t4-speed-benchmark`. Use the Kaggle2 configuration directory `D:/下载/Key/.kaggle2_cli` containing `kaggle.json` and select a T4 accelerator. It uses one T4 on either a one- or two-device allocation.

`benchmark.py` embeds the repository DeMol model and uses Kaggle's Torch and NetworkX runtime. It verifies and unpacks the pinned PyG 2.6.1, OGB 1.3.6, outdated 0.2.2, and littleutils 0.2.4 wheels from the private `kaseichou/demol-500k-benchmark-wheels-v1` dataset. Training graphs come from the [accepted Kaggle2 read-only 500K mount](../../../platforms/_records/kaggle/pcqm_fixed_datasets_kaggle2_v1/README.md). The benchmark checks the manifest and touched shard bytes, uses 4,096 sampled training rows from four shards, and draws large real graphs from those same shards.

Each case uses the same repeated molecule order, with 30 warmup and 250 measured updates. Step time includes loading the collated batch, transfer, forward, loss, backward, clipping, AdamW, and a primary EMA. Throughput uses elapsed measured steps. Peak allocated and reserved GPU memory use decimal MB. The JSON also records nonfinite loss and gradient steps and the synthetic and real large-graph checks. Expected wall time is 10–15 minutes. The kernel prints the summary it writes to `/kaggle/working/bench_summary.json`.
