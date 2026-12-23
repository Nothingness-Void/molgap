"""Net time of each mode over the stage's production schedule, from the retrieved results.jsonl files (CPU only).

  score.py --retrieved DIR [--out result.json]
net = one-time cost + passes * (ms/step * steps of a pass + evaluation). One-time cost: graph = packs beyond what the
owner already collates at startup + the larger of bucket capture and the first sweep beyond the steady rate;
compile = first sweep beyond the steady rate. Modes with compiled evaluation add its first-call excess. Numbers for a whole pass
and schedule are extrapolated from the timed batches (estimated, not measured); `full` records are measured passes.
"""
import argparse
import json
from pathlib import Path

SCHEDULE = dict(m2=50, c1=20, half=60)
STATIC = ("graph", "graph_compile")


def records(retrieved):
    out = []
    for path in sorted(Path(retrieved).rglob("results.jsonl")):
        lane = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        setup = next(r for r in lane if r["section"] == "setup")
        out += [dict(r, setup=setup) for r in lane]
    return out


def summarize(rows):
    result = {}
    for stage, passes in SCHEDULE.items():
        timing = {r["mode"]: r for r in rows if r["section"] == "timing" and r.get("stage") == stage and "ms_per_step" in r}
        if "old" not in timing:
            continue
        setup = timing["old"]["setup"]
        steps, old_eval = setup["batches"], timing["old"]["eval_seconds"]
        packs = setup["pack_seconds"] - (0.0 if stage == "c1" else setup["pack_collate_seconds"])
        table = {}
        for mode, r in timing.items():
            train = r["ms_per_step"] * steps / 1000
            evaluation = r.get("eval_seconds", old_eval)
            one_time = 0.0
            excess = max(0.0, r["first_sweep_seconds"] - r["ms_per_step"] * r["steps"] / 1000)
            if mode in STATIC:  # the first sweep also holds what compiles outside capture
                one_time += packs + max(r["capture_seconds"], excess)
            if mode == "compile":
                one_time += excess
            if "compile" in mode:
                one_time += max(0.0, r["eval_first_seconds"] - r["eval_seconds"])
            table[mode] = dict(ms_per_step=r["ms_per_step"], step_speedup=timing["old"]["ms_per_step"] / r["ms_per_step"],
                               train_pass_s=train, eval_s=evaluation, pass_with_eval_s=train + evaluation,
                               one_time_s=one_time, net_schedule_s=one_time + passes * (train + evaluation),
                               peak_allocated_gb=r["peak_allocated_gb"], peak_reserved_gb=r["peak_reserved_gb"],
                               gpu_busy_over_wall=r.get("gpu_busy_over_wall"), replays=r.get("replays"),
                               owner_steps=r.get("owner_steps"),
                               compiled_after_warmup=r.get("compiled_graphs_after_warmup"))
        for row in table.values():
            row["net_speedup"] = table["old"]["net_schedule_s"] / row["net_schedule_s"]
        result[stage] = dict(passes=passes, steps_per_pass=steps, buckets=setup["buckets"], pack_seconds=setup["pack_seconds"],
                             pack_gb=setup["pack_gb"], collate_seconds=setup["collate_all_batches_seconds"], modes=table)
    for section in ("parity", "dropout", "full"):
        result[section] = [{k: v for k, v in r.items() if k != "setup"} for r in rows if r["section"] == section]
    result["errors"] = [{k: v for k, v in r.items() if k != "setup"} for r in rows if "error" in r or "skipped" in r]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = summarize(records(args.retrieved))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for stage in SCHEDULE:
        if stage in result:
            print(f"== {stage}: {result[stage]['passes']} passes, {result[stage]['steps_per_pass']} steps")
            for mode, row in result[stage]["modes"].items():
                print(f"  {mode:14s} {row['ms_per_step']:7.1f} ms/step  step x{row['step_speedup']:.2f}  pass "
                      f"{row['train_pass_s']:6.1f}+{row['eval_s']:5.1f}s  once {row['one_time_s']:6.1f}s  net "
                      f"x{row['net_speedup']:.2f}  vram {row['peak_reserved_gb']:.2f} GB  busy {row['gpu_busy_over_wall']}")
    for section in ("parity", "dropout", "full", "errors"):
        for row in result[section]:
            print(section, json.dumps(row)[:700])


if __name__ == "__main__":
    main()
