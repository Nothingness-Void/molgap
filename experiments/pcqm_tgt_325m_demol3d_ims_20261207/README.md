# DeMol3D D3_full at 3.25M

Stage 2 trains on noisy DFT distances. Stage 3 starts from the Stage 2 EMA and draws one symmetric distance per heavy-atom pair from frozen M1 with dropout active. Both stages train on source indices 0 through 3,249,999. No evaluation split is opened.

The builder checks the full source-index range of each input shard, writes atomic shard caches, and compares each shard's atom-feature bytes and molecule boundaries with the existing packed store. The published cells file and manifest preserve those checks and bind to the packed topology SHA-256. SPSE values are log-transformed walk counts. Signed 16-bit fixed-point codes use the same two bytes as FP16 and bound absolute error to 0.000489 over the supported range. The manifest reports actual reconstruction error and the error that native FP16 would have produced.

CUDA training keeps compact tensors resident and uses CPU offsets to supply exact output sizes for GPU collation. On Linux, the startup copy drops mapped pages after each 64 MiB block. Pass checkpoints retain optimizer, EMA, and RNG state. Exit 2 indicates a planned pause. Relaunch with the same configuration and output directory to continue from the latest committed pass.

The final strict-FP32 sanity check scores 10,000 in-sample training rows. Stage 2 writes both EMA exports before enforcing a 5 meV usage margin. Stage 3 verifies the Stage 2 completion manifest, the accepted M1 file SHA-256, and the in-memory M1 weight hash after each pass. The 512-row rehearsal records Stage 2's usage gate without enforcing it.

## Local rehearsal

From the worktree root:

```powershell
& 'D:/文档/molgap/.venv/Scripts/python.exe' -B platforms/local/run.py --script experiments/pcqm_tgt_325m_demol3d_ims_20261207/verify_local.py
```

The verifier builds and checks the deterministic archive, builds cells with one worker from the first 512 training rows, compares the CUDA batches and forward outputs with the retained CellShard implementation, and runs pause and resume in fresh subprocesses for both stages. It saves measurements and logs under `rehearsal/`.

## IMS layout

Extract the output of `build_ims_bundle.py` into `/lustre/home/users/sm2/chou/molgap-tgt-325m-demol3d-20261207/code`. The PBS scripts read the existing packed topology, manifest, and M1 from their owning IMS directories. The job order is `cells_325m.pbs`, `stage2_demol3d.pbs`, then `stage3_demol3d.pbs`. Start Stage 3 after Stage 2 has produced its completion manifest. Outputs are written under the experiment's `output/` directory.
