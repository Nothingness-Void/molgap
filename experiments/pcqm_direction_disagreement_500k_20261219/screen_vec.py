"""POST-HOC supplementary (not gating, protocol.md verdict is already fixed by screen.py): does the 32-channel channel-wise
disagreement |f_ij - f_ji| add information to a calibrator that already sees the symmetric average vector? Same cross-fit, parts and
bootstrap as screen.py, on a 25% random subsample of eligible pairs. Arms: C control, D candidate (reference), S avg vector, SD avg vector + |diff|.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import calib  # noqa: E402
import screen as sc  # noqa: E402

HERE = Path(__file__).resolve().parent
KEYS = sc.KEYS + ("vec_s", "vec_d")


def main():
    groups = dict(np.load(sc.EVID / "mol_groups.npz"))
    graph_h, group_h = groups["graph"], groups["group"]
    report = {}
    for name in "AB":
        train_rows, _ = sc.HALF[name]
        z = np.load(sc.EVID / f"pairs_{name}_vec.npz")
        d = {k: z[k] for k in KEYS}
        in_train = np.zeros(len(graph_h), bool)
        in_train[train_rows[0]:train_rows[1]] = True
        mol = d["mol"].astype(np.int64)
        keep = (graph_h[mol] != sc.EMPTY_KEY) & ~np.isin(graph_h[mol], np.unique(graph_h[in_train & (graph_h != sc.EMPTY_KEY)]))
        is_test = (group_h[mol] % 10) < 4
        cal, test = sc.subset(d, keep & ~is_test), sc.subset(d, keep & is_test)
        t0 = time.time()
        fitted = {arm: calib.fit(cal, arm, limit=1_000_000) for arm in ("control", "candidate", "avgvec", "avgvec_diff")}
        score = {arm: sc.brier(calib.predict(m, test, arm), test["label"]) for arm, m in fitted.items()}
        score["original"] = sc.brier(np.stack([test["mn"], test["mf"], 1.0 - test["mn"] - test["mf"]], 1).astype(np.float32), test["label"])
        out = dict(pairs=int(len(test["mol"])), seconds=time.time() - t0, n_iter={a: int(m.n_iter_) for a, m in fitted.items()})
        for tag, first, second in (("candidate_vs_control", "control", "candidate"), ("avgvec_vs_control", "control", "avgvec"),
                                   ("avgvec_diff_vs_avgvec", "avgvec", "avgvec_diff"), ("avgvec_diff_vs_control", "control", "avgvec_diff"),
                                   ("control_vs_original", "original", "control")):
            out[tag] = {band: sc.paired(test["mol"], score[first], score[second], m) for band, m in
                        (("3-6", None), ("3", test["spd"] == 3), ("4-6", test["spd"] >= 4))}
        report[name] = out
        print(name, json.dumps({k: v["3-6"] for k, v in out.items() if isinstance(v, dict) and "3-6" in v}), flush=True)
    (HERE / "screen_vec_result.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
