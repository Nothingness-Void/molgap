"""Score finished checkpoints on the tail_holdout_v1 role (TRAIN rows 3_250_000..3_378_605).

The tail is reserved: no run may train or select on it, and a run with train_rows > TAIL_START is refused.
Official validation and test are never read. The model comes from a scorer file (--scorer; contract in the
default, pcqm_gptrans_scorer.py), which returns predictions and never gets labels.
Graphs are the stored topology shards; the csv supplies labels only, to normalise each run with the mean/std of its
own train rows. --weights-key is model for selected_model.pt and ema for a last_checkpoint.pt snapshot. --dev-range
also scores development rows (TRAIN rows), so the weights can be checked against the MAE the run recorded before the
tail number is trusted.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcqm_official_valid_eval as base
from pcqm_gptrans_scorer import gptrans_scorer  # experiments import it from here

TAIL_START, TAIL_END, SHARD_ROWS = 3_250_000, 3_378_606, 50_000
ROLE = "tail_holdout_v1"


def parse_run(text):
    name, rest = text.split("=", 1)
    path, rows = rest.rsplit(":", 1)
    return name, Path(path), int(rows)


def parse_range(text):
    start, stop = (int(part) for part in text.split(":"))
    assert 0 <= start < stop <= TAIL_START, "development rows must be TRAIN rows below the tail"
    assert start % SHARD_ROWS == 0 and stop % SHARD_ROWS == 0, "development range must be shard aligned"
    return start, stop


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", required=True, help="folder holding the extracted pcqm4m-v2 directory")
    parser.add_argument("--data-root", required=True, help="pcqm_full_train_v1 root with store/topology/train shards")
    parser.add_argument("--run", action="append", required=True, metavar="NAME=CHECKPOINT:TRAIN_ROWS")
    parser.add_argument("--dev-range", type=parse_range, help="START:STOP of the runs' development role")
    parser.add_argument("--expect-dev-mae", type=float, help="recorded dev MAE (eV) of the first run, checked to 1e-4")
    base.add_scorer_arguments(parser)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save-predictions", help="folder for per-row eV predictions, one file per run and set")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "src"))
    args = parser.parse_args(argv)
    sys.path.insert(0, args.src)
    runs = [parse_run(text) for text in args.run]
    for name, _, rows in runs:
        if rows > TAIL_START:
            raise SystemExit(f"STOP: {name} trained on {rows} rows and overlaps {ROLE} (starts at {TAIL_START})")
    from molgap.pcqm_topology import load_packed_topology_shard
    from ogb.lsc import PCQM4Mv2Evaluator
    base.setup_determinism()
    device = torch.device(args.device)
    raw_csv = Path(args.raw_dir) / "pcqm4m-v2" / "raw" / "data.csv.gz"
    labels = base.csv_labels(raw_csv, max(rows for _, _, rows in runs))

    def rows_of(start, stop):
        graphs = []
        for shard in range(start // SHARD_ROWS, (stop - 1) // SHARD_ROWS + 1):
            path = Path(args.data_root) / "store" / "topology" / "train" / f"train_shard_{shard:04d}.pt"
            graphs += [g for g in load_packed_topology_shard(path)]
        ids = [int(g.source_idx) for g in graphs]
        assert ids == list(range(start, stop)), "stored shards do not cover the requested rows in order"
        return graphs, hashlib.sha256(json.dumps(ids).encode()).hexdigest()

    assert args.dev_range or args.expect_dev_mae is None, "--expect-dev-mae needs --dev-range"
    sets, digests = {}, {}
    sets["development"], digests["development"] = rows_of(*args.dev_range) if args.dev_range else ([], None)
    sets[ROLE], digests[ROLE] = rows_of(TAIL_START, TAIL_END)  # development first: its check runs before the tail is scored
    evaluator = PCQM4Mv2Evaluator()
    load, predict, recipe, scorer = base.load_scorer(args)
    results = {}
    for name, path, rows in runs:
        targets = labels[:rows].double()
        mean, std = float(targets.mean()), float(targets.std(correction=1))
        if hasattr(recipe, "target_mean_eV"):
            assert abs(recipe.target_mean_eV - mean) < 1e-6 and abs(recipe.target_std_eV - std) < 1e-6, "recipe normalisation differs from csv"
        model = load(path, device)
        results[name] = {"train_rows": rows, "checkpoint_sha256": base.sha256(path)}
        for key, graphs in sets.items():
            if not graphs:
                continue
            truth = torch.cat([g.y for g in graphs]).double()
            pred = base.predict_only(predict, model, graphs, mean, std, device)
            if args.save_predictions:
                folder = Path(args.save_predictions)
                folder.mkdir(parents=True, exist_ok=True)
                torch.save({"pred_ev": pred.float(), "truth_ev": truth.float()}, folder / f"{name}_{key}.pt")
            results[name][key] = {"mae_ev": float(evaluator.eval({"y_pred": pred.float(), "y_true": truth.float()})["mae"]), "rows": len(graphs)}
            if key == "development" and name == runs[0][0] and args.expect_dev_mae is not None:
                observed = results[name][key]["mae_ev"]
                if abs(observed - args.expect_dev_mae) > 1e-4:
                    raise SystemExit(f"STOP: dev MAE {observed:.6f} differs from recorded {args.expect_dev_mae:.6f}; the tail was not scored")
    evidence = {"format": "molgap-tail-holdout-eval-v1", "role": ROLE, "rows": [TAIL_START, TAIL_END],
                "tail_source_idx_sha256": digests[ROLE], "dev_range": args.dev_range, "dev_source_idx_sha256": digests["development"],
                "protected_roles_read": {"official_validation": False, "test_dev": False, "test_challenge": False},
                "results": results, "scorer": scorer, "script_sha256": base.sha256(__file__), "environment": base.environment(),
                "per_row_predictions_saved": bool(args.save_predictions)}
    Path(args.out).write_text(json.dumps(evidence, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
