"""Local wiring check of noise_chain.py on the real trainers and real train/dev rows (rows < 550000 only).

  1. member recipe: identity and distances equal the owner's Stage2Task bit for bit
  2. --noise-nu reaches noise.smooth_noise, --noise-type selects the torsion path, a changed noise changes the identity
  3. --init-seed changes the backbone weights (42 vs 44)
  4. a 20-step stage m2 run per arm (real data, 2 passes over 2560 rows, gate 2 on 2048 dev rows), resume with the same
     flags, and resume refusal with a changed tau
Run each part through local_sched with --gpu. Results: --out (JSON).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import noise_chain as nc  # noqa: E402

CHOSEN = dict(nu=3.0, sigma=0.218, tau_deg=23.0)


def wiring(out):
    chain = nc.owner(nc.POLAR, "polar_chain")
    import torch
    from torch import nn
    import noise
    import stage2_train
    from engine import LOCAL
    from sidecar import Cohort, sidecar_shards
    owner_task = stage2_train.Stage2Task
    shards = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
    train = Cohort(LOCAL["fixed"], shards, "train", rows=2048)
    from sidecar import to_device
    batch = to_device(train.make_batch(np.arange(256)), "cuda")
    cfg = {**stage2_train.load_config("stage2"), "noise_sigma": 0.15}
    new = lambda: dict(noise_type=None, noise_nu=None, noise_sigma=None, noise_tau_deg=None)  # noqa: E731

    def build(**flags):
        stage2_train.Stage2Task = owner_task  # each patch starts from the owner's class
        stage2_train.load_config = original_load
        args = SimpleNamespace(**{**new(), **flags})
        name, _ = nc.patch_noise(chain, args)
        return name, stage2_train.Stage2Task, stage2_train.load_config("stage2")

    original_load = stage2_train.load_config
    result = {}
    stub = lambda: nn.Linear(1, 1)  # noqa: E731  (the model is not used by distances)
    # 1. member recipe is the owner's code path
    name, task_class, loaded = build()
    old, mine = owner_task(cfg, (0.0, 1.0), [], model=stub()), task_class(loaded | {"noise_sigma": 0.15}, (0.0, 1.0), [], model=stub())
    result["member_identity_equal"] = old.identity() == mine.identity()
    result["member_distances_bit_equal"] = bool(torch.equal(old.distances(batch, 7), mine.distances(batch, 7)))
    _, cls1, loaded1 = build(noise_type="smooth", noise_nu=1.0, noise_sigma=0.15)
    loaded1["noise_sigma"] = stage2_train.ARMS["M2_nu1"]
    result["explicit_smooth_nu1_bit_equal_to_member"] = bool(torch.equal(cls1(loaded1, (0.0, 1.0), [], model=stub()).distances(batch, 7),
                                                                        old.distances(batch, 7)))
    # 2. nu reaches smooth_noise; torsion selected by flag; identity follows the noise
    seen, original = [], noise.smooth_noise

    def spy(dense, mask, sigma, generator, *, nu=1.0, normalize=True):
        seen.append((nu, sigma))
        return original(dense, mask, sigma, generator, nu=nu, normalize=normalize)

    noise.smooth_noise = spy
    name3, cls3, loaded3 = build(noise_type="smooth", noise_nu=CHOSEN["nu"], noise_sigma=CHOSEN["sigma"])
    loaded3["noise_sigma"] = stage2_train.ARMS[name3]
    task3 = cls3(loaded3, (0.0, 1.0), [], model=stub())
    d3 = task3.distances(batch, 7)
    noise.smooth_noise = original
    result["smooth_nu3"] = dict(arm=name3, smooth_noise_args_nu_sigma=seen, nu_differs_from_member=not torch.equal(d3, old.distances(batch, 7)))
    nameT, clsT, loadedT = build(noise_type="torsion", noise_tau_deg=CHOSEN["tau_deg"])
    loadedT["noise_sigma"] = stage2_train.ARMS[nameT]
    taskT = clsT(loadedT, (0.0, 1.0), [], model=stub())
    dT = taskT.distances(batch, 7)
    result["torsion"] = dict(arm=nameT, finite=bool(torch.isfinite(dT).all()), identity=taskT.identity(),
                             same_seed_same_noise=bool(torch.equal(dT, taskT.distances(batch, 7))),
                             next_step_differs=not torch.equal(dT, taskT.distances(batch, 8)))
    result["identity_differs"] = dict(member_vs_nu3=old.identity() != task3.identity(), nu3_vs_torsion=task3.identity() != taskT.identity(),
                                      member_vs_nu3_cfg=cfg != loaded3)
    # 3. init seed reaches the backbone (hash the backbone alone: the heads draw from the global generator)
    import models
    hashes = {}
    for label, seed in (("42", 42), ("44", 44), ("44_again", 44)):
        chain.INIT_SEED = seed
        chain.patch(None)
        hashes[label] = stage2_train.weight_hash(models.bare_backbone())
    result["backbone_hashes"] = hashes
    result["backbone_42_differs_from_44"] = hashes["42"] != hashes["44"]
    result["backbone_44_repeatable"] = hashes["44"] == hashes["44_again"]
    # same order as stage2_train.main: torch.manual_seed(cfg seed 42), then TGTNet("m2") with INIT_SEED 44
    torch.manual_seed(42)
    chain.INIT_SEED = 44
    chain.patch(None)
    result["m2_model_hash_seed44_main_order"] = stage2_train.weight_hash(stage2_train.TGTNet("m2"))
    smoke = HERE / "evidence" / "smoke.json"
    if smoke.is_file():
        logged = [line for run_ in json.loads(smoke.read_text())["smoke"] for line in run_["lines"] if line.startswith("M2_INIT")]
        result["matches_smoke_M2_INIT_hash"] = all(result["m2_model_hash_seed44_main_order"] in line for line in logged) and bool(logged)
    out["wiring"] = result


def run(label, extra, workdir, expect_fail=False):
    command = [sys.executable, "-X", "utf8", str(HERE / "noise_chain.py"), "--stage", "m2", "--init-seed", "44",
               "--out", str(workdir), "--rows", "2560", "--dev-rows", "2048", "--passes", "2", *extra]
    env = {**os.environ, "TGT_VRAM_LIMIT_GB": "6.5", "TGT_RSS_LIMIT_GB": "7"}
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
    lines = [line for line in (done.stdout + done.stderr).splitlines()
             if line.startswith(("NOISE_RECIPE", "M2_INIT", "GATE2", "TRAIN_LOG")) or "Checkpoint training identity changed" in line]
    return dict(label=label, returncode=done.returncode, lines=[line[:600] for line in lines], expect_fail=expect_fail,
                stderr_tail=(done.stderr.strip().splitlines()[-6:] if done.returncode else []))


def smoke(out, workdir):
    arms = {"nu3": ["--noise-type", "smooth", "--noise-nu", "3", "--noise-sigma", "0.218"],
            "tors": ["--noise-type", "torsion", "--noise-tau-deg", "23"]}
    runs = []
    for arm, flags in arms.items():
        runs.append(run(f"{arm}: fresh 20 steps", flags, workdir / arm))
    runs.append(run("nu3: resume, same flags", arms["nu3"], workdir / "nu3"))
    runs.append(run("tors: resume, tau 24 (must refuse)", ["--noise-type", "torsion", "--noise-tau-deg", "24"], workdir / "tors", True))
    runs.append(run("member recipe: fresh 20 steps", [], workdir / "member"))
    out["smoke"] = runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("part", choices=("wiring", "smoke"), help="separate processes keep host RAM within one cohort")
    args = parser.parse_args(argv)
    result = {}
    wiring(result) if args.part == "wiring" else smoke(result, args.workdir)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
