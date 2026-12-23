# Decision (2026-12-22): ABANDON by protocol.md

2,000 dev molecules, 197,036 pairs, accepted 500K M1, CPU. Numbers: result.json.
Pairs < 8 A, MAE in A: M1 mean 0.1906 (best baseline), median 0.1951, mode 0.2192, P1 (weighted-L1 3D fit) 0.2056,
P2 (maximum-likelihood 3D fit) 0.2447. P1/mean = 1.079, paired difference +0.0131..+0.0168. Sanity: true distances embed with 2e-6 A.
P1 is worse at every hop count (2-hop 0.031 -> 0.042, >=4 hop 0.339 -> 0.364).
Do not build a geometric projection step of this form. The Gap effect was not measured.

Record gap: the RML prospective registration failed (unsupported cost category) and the shell chain did not stop, so the probe
ran without a registered trajectory. protocol.md and probe.py were committed before the full run (96652a112); a 24-molecule
plumbing run had been seen before that commit, after the protocol file was written. No trajectory is back-filled.
