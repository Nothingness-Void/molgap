"""Calibrator features and fitting (numpy / sklearn only). Both arms use identical settings; only the extra feature group differs."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CATEGORICAL = [10, 11]  # element of the low / high end
HGB = dict(loss="log_loss", max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
           early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=7, categorical_features=CATEGORICAL)


def make_x(d, arm):
    """d: mapping of per-pair numpy arrays. arm: 'control' | 'candidate'. Width is identical for the two protocol arms (19)."""
    mn, mf = d["mn"].astype(np.float32), d["mf"].astype(np.float32)
    tot = mn + mf
    common = [d["spd"], d["c"] - d["a"], d["a"], d["hn"], d["hf"], d["ent"], mn, mf, mn / np.maximum(tot, 1e-9), tot,
              d["elem_lo"], d["elem_hi"], d["deg_lo"], d["deg_hi"], d["ring_lo"], d["ring_hi"]]
    if arm == "control":
        extra = [1.0 - tot, np.log(mn + 1e-6), np.log(mf + 1e-6)]
    elif arm == "candidate":
        extra = [d["dn"], d["df"], d["do"]]
    elif arm == "candidate_ws":  # disclosed deviation of the first run: |difference of window masses|
        extra = [d["dn_ws"], d["df_ws"], d["do_ws"]]
    elif arm == "avgvec":  # post-hoc supplementary: symmetric 32-channel average vector
        extra = list(np.asarray(d["vec_s"], np.float32).T)
    elif arm == "avgvec_diff":  # average vector + absolute channel-wise disagreement
        extra = [*np.asarray(d["vec_s"], np.float32).T, *np.asarray(d["vec_d"], np.float32).T]
    else:
        raise ValueError(arm)
    return np.stack([np.asarray(c, np.float32) for c in (*common, *extra)], 1)


def molecule_weights(mol):
    """Pair weight = 1 / (number of eligible pairs of its molecule) so molecules count equally; mean 1."""
    _, inverse, counts = np.unique(mol, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return (w / w.mean()).astype(np.float32)


def fit(d, arm, limit=1_500_000, seed=3):
    """Fit one calibrator on the pair dict d (same pair subsample for both arms because the seed and sizes are identical)."""
    n = len(d["mol"])
    keep = np.arange(n) if n <= limit else np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))
    weight = molecule_weights(d["mol"])[keep]
    sub = {k: v[keep] for k, v in d.items()}
    model = HistGradientBoostingClassifier(**HGB)
    model.fit(make_x(sub, arm), d["label"][keep], sample_weight=weight)
    return model


def predict(model, d, arm):
    return model.predict_proba(make_x(d, arm)).astype(np.float32)  # columns = classes 0 near, 1 far, 2 outside
