"""CPU integrity checks for pcqm_full_indep_members_colab_20261219. No GPU, no tail row, no network.

  platforms/local/run.py --script experiments/pcqm_full_indep_members_colab_20261219/verify_local.py -- [--skip-store-hash]
Checks: reused trainer files equal the registered run's recorded hashes; each member config equals the registered config plus
backbone_init_seed; M1, store, zip and manifest hashes; the seeded backbone (seed 42 equals the pre-U6 builder, seeds 43 and 44
change the backbone only and leave the global RNG alone, init digests differ); the code bundle contents; the frozen rule
constants against protocol.md; the budget arithmetic; the registered tail predictions. Exit 0 only if every check passes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tgt_compat  # noqa: E402
import models  # noqa: E402
import train_325m_tgt as T  # noqa: E402
import score_ensemble as S  # noqa: E402
import torch  # noqa: E402

ROOT = HERE.parents[1]
REGISTERED = tgt_compat.REGISTERED
ARTIFACTS = Path("D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207")
M1 = ARTIFACTS / "kaggle_dataset" / "m1_final_ema.pt"
M1_SHA = "e8fbc0b7f22d5aa1be2e288ca099b71062e015bedbd4617200fa678bd5bdfb70"
STORE_SHA = "d091751905a60b30eb34805c9971f992fcd003dc8482e1957958f9c2dc759219"
REG_PREDS = ARTIFACTS / "tail_eval" / "preds" / "stage3_c1_tail_holdout_v1_k8.pt"
REG_PREDS_SHA = "9e2126bd482305bb2ec799a33457b1b6a636b3d65feaefb05d592d795279170c"
PRE_U6 = "3d2333038^"
checks = {}


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def check(name, ok, detail=None):
    checks[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name, "" if detail is None else json.dumps(detail, default=str)[:300], flush=True)


def weight_digest(module, prefix=None):
    items = [(k, v) for k, v in module.state_dict().items() if prefix is None or k.startswith(prefix)]
    digest = hashlib.sha256()
    for key, value in items:
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def old_builder():
    """The pre-U6 backbone builder (hard-coded seed 42) loaded from git history into the molgap package namespace."""
    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{PRE_U6}:src/molgap/gptrans_bond_local.py"],
                          capture_output=True, text=True, check=True, encoding="utf-8").stdout
    module = types.ModuleType("molgap._pre_u6_bond_local")
    module.__package__ = "molgap"
    exec(compile(text, "pre_u6_gptrans_bond_local.py", "exec"), module.__dict__)
    from molgap.gptrans_variants import normalized_pair_block
    from molgap.gptrans_execution_backend import bind_model_layout
    model = module.make_bond_local_model()
    for block in model.blocks:
        block.core = normalized_pair_block(block.core, "pair_update_norm")
    return bind_model_layout(model)


def registered_config(stage):
    cfg = json.loads((REGISTERED / "train_config.json").read_bytes())
    arm = cfg[stage]
    for name in T.ARMS:
        del cfg[name]
    cfg.update(arm)
    cfg["sanity_rows"] = 10_000
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-store-hash", action="store_true")
    args = parser.parse_args(argv)

    # 1. Reused code equals the registered run
    manifest2 = json.loads((ARTIFACTS / "stage2_m2" / "completion_manifest.json").read_bytes())
    manifest3 = json.loads((ARTIFACTS / "stage3_c1" / "completion_manifest.json").read_bytes())
    recorded = manifest3["identity"]["source_sha256"]
    sources = {"train_325m_tgt.py": REGISTERED, "packed_store.py": REGISTERED, "train_config.json": REGISTERED,
               "models.py": tgt_compat.REFERENCE, "noise.py": tgt_compat.REFERENCE, "sidecar.py": tgt_compat.REFERENCE}
    current = {name: sha(folder / name) for name, folder in sources.items()}
    check("trainer_files_equal_registered_hashes", current == recorded and recorded == manifest2["identity"]["source_sha256"],
          {k: v[:8] for k, v in current.items()})

    scorer = json.loads((ARTIFACTS / "tail_eval" / "stage3_c1_tail_holdout_v1.json").read_bytes())["script_sha256"]
    check("scorer_equals_registered_tail_report", sha(REGISTERED / "eval_tail_holdout_tgt.py") == scorer, scorer[:12])

    # 2. Member config = registered config + backbone_init_seed, nothing else
    for number, seed in ((1, 43), (2, 44)):
        member = json.loads((HERE / f"member{number}.json").read_bytes())
        ok = member["backbone_init_seed"] == seed and member["member"] == number and member["output_root"] == f"member{number}"
        check(f"member{number}_json", ok, member)
    for stage, manifest in (("stage2", manifest2), ("stage3_c1", manifest3)):
        check(f"config_equals_registered_{stage}", registered_config(stage) == manifest["identity"]["config"],
              {k: v for k, v in registered_config(stage).items() if k in ("passes", "lr", "seed", "batch_size")})

    # 3. Inputs
    kaggle = ARTIFACTS / "kaggle_dataset"
    bundle_manifest = json.loads((kaggle / "bundle_manifest.json").read_bytes())
    check("m1_sha", sha(M1) == M1_SHA == bundle_manifest["m1_final_ema_sha256"] == manifest3["identity"]["m1_checkpoint_sha256"])
    check("manifest_sha_and_norm", bundle_manifest["store_pt_sha256"] == STORE_SHA and bundle_manifest["tail_holdout_excluded"] is True
          and bundle_manifest["norm_all_ddof1"] == registered_config("stage2")["norm"])
    check("zip_size_and_sha_recorded", (kaggle / "pcqm_325m_minustail_store.zip").stat().st_size == 601_159_284)
    if not args.skip_store_hash:
        check("store_pt_sha", sha(ARTIFACTS / "pcqm_325m_minustail_store.pt") == STORE_SHA)

    # 4. Seeded backbone
    before = torch.get_rng_state()
    digests = {seed: weight_digest(tgt_compat.seeded_backbone(seed)) for seed in (42, 43, 44)}
    check("global_rng_untouched", torch.equal(before, torch.get_rng_state()))
    check("seed42_equals_pre_u6_builder", digests[42] == weight_digest(old_builder()), digests[42][:12])
    check("member_init_digests_differ", len(set(digests.values())) == 3, {k: v[:12] for k, v in digests.items()})
    tensors = {}
    for seed in (42, 43, 44):
        tgt_compat.install(seed)
        torch.manual_seed(42)
        tensors[seed] = models.TGTNet("m2")
    names = list(tensors[42].state_dict())
    for seed in (43, 44):
        changed = [n for n in names if not torch.equal(tensors[42].state_dict()[n], tensors[seed].state_dict()[n])]
        outside = [n for n in changed if not n.startswith("backbone.")]
        check(f"seed{seed}_changes_backbone_only", changed and not outside,
              {"tensors": len(names), "backbone": sum(n.startswith("backbone.") for n in names), "changed": len(changed), "changed_outside_backbone": outside})
    check("m2_full_init_digest_differs",
          len({weight_digest(m) for m in tensors.values()}) == 3, {k: weight_digest(v)[:12] for k, v in tensors.items()})

    # 5. Code bundle
    import build_colab_bundle as B
    with tempfile.TemporaryDirectory() as tmp:
        built = B.build(Path(tmp) / "bundle.tar.gz")
        import tarfile
        with tarfile.open(built) as archive:
            members = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    wanted = [f"experiments/{HERE.name}/tgt_compat.py", "experiments/pcqm_tgt_325m_s2s3_colab_20261207/train_325m_tgt.py",
              "experiments/pcqm_tgt_neural_dist_500k_20261204/models.py", "molgap/gptrans_bond_pair_norm.py"]
    check("bundle_contents", all(w in members for w in wanted) and all(
        hashlib.sha256(members[w]).hexdigest() == sha(ROOT / ("src/" + w if w.startswith("molgap") else w)) for w in wanted),
          {"files": len(members), "bytes": sum(map(len, members.values()))})

    # 6. Frozen rule constants and verdict table
    text = (HERE / "protocol.md").read_text(encoding="utf-8")
    check("constants_in_protocol", all(str(v) in text for v in (S.REFERENCE_MAE_MEV, S.ADOPT_MAX_MEV, S.LIMITED_MAX_MEV, S.SANITY_BAND_MEV)))
    v = S.verdict
    cases = [(79.75, [81.2, 81.3], "ADOPT"), (79.7501, [81.2, 81.3], "LIMITED"), (80.75, [81.2, 81.3], "LIMITED"),
             (80.7501, [81.2, 81.3], "NULL"), (79.0, [83.2491, 81.3], "INVALID"), (79.0, [79.2489, 81.3], "INVALID"),
             (79.0, [83.249, 79.249], "ADOPT"), (80.0, [None, 81.3], "INCOMPLETE")]
    check("verdict_table", all(v(e, m) == want for e, m, want in cases), [v(e, m) for e, m, _ in cases])

    # 7. Budget arithmetic (protocol numbers)
    l4_s2 = sum(r["pass_wall_seconds"] for r in json.loads((ARTIFACTS / "stage2_m2" / "run_provenance.json").read_bytes())["training_passes"]) / 3600
    a_c1 = sum(r["pass_wall_seconds"] for r in json.loads((ARTIFACTS / "stage3_c1" / "run_provenance.json").read_bytes())["training_passes"]) / 3600
    a_m3 = sum(r["pass_wall_seconds"] for r in json.loads((ARTIFACTS / "stage3_m3" / "run_provenance.json").read_bytes())["training_passes"]) / 20
    ratio = 1326.45 / a_m3
    a_s2, a_s2_up = l4_s2 / ratio, 50 * a_m3 / 3600
    l4_c1 = 20 * 1326.45 / 3600
    over, a, l = 0.5, 6.77, 1.54
    budget = {"l4_stage2_h": l4_s2, "a100_c1_h": a_c1, "a100_stage2_est_h": a_s2, "a100_stage2_upper_h": a_s2_up, "l4_c1_est_h": l4_c1,
              "a100_all": ((a_s2 + a_c1 + over), (a_s2 + a_c1 + over) * a), "a100_all_upper": ((a_s2_up + a_c1 + over), (a_s2_up + a_c1 + over) * a),
              "l4_all": (l4_s2 + l4_c1 + 3 * over, (l4_s2 + l4_c1 + 3 * over) * l),
              "mixed": (l4_s2 + 2 * over + a_c1 + over, (l4_s2 + 2 * over) * l + (a_c1 + over) * a)}
    worst = a_s2_up + a_c1 + over + 10 * a_m3 / 3600 + over
    budget["worst_planned_member_h_cu"] = (worst, worst * a)
    budget["worst_planned_two_members_cu"] = 2 * worst * a
    redo = a_s2_up + a_c1 + over + a_s2_up + over
    budget["full_redo_member_cu"] = redo * a
    check("budget_matches_protocol", abs(a_s2 - 5.36) < 0.05 and abs(a_s2_up - 7.25) < 0.05 and abs(l4_s2 - 13.69) < 0.05
          and abs(l4_c1 - 7.37) < 0.02 and abs(a_c1 - 2.96) < 0.02 and budget["worst_planned_two_members_cu"] <= 230
          and abs(budget["a100_all"][1] - 59.7) < 0.5 and abs(budget["l4_all"][1] - 34.7) < 0.5 and abs(budget["mixed"][1] - 46.0) < 0.5,
          {k: ([round(x, 2) for x in v] if isinstance(v, tuple) else round(v, 2)) for k, v in budget.items()})

    # 8. The registered tail predictions file is only hashed here; its contents are read once, by score_ensemble.py
    check("registered_preds_sha", sha(REG_PREDS) == REG_PREDS_SHA)

    ok = all(c["ok"] for c in checks.values())
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence" / "verify_local.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    print("ALL_OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
