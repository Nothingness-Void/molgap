"""Write members.json: ckpt paths, sha256, size, arch (read from each checkpoint's own identity), reference files.

  CUDA_VISIBLE_DEVICES=-1 python make_members.py
"""
import json

import acc1_common as C

R = "D:/molgap-artifacts/stage1-ceiling-push-20261211"
M1_FILE = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"
M1 = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k"
C1 = ("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/"
      "C1_exrbf_frozen/final_ema.pt")
SOUP = f"{R}/retrieved_w2/molgap-s1-ceiling-w2-c1fine/molgap-s1-ceiling-w2-c1fine"
FRONTS = {
    "m1_molmean": f"{M1}/M1_molmean", "m1_softbin": f"{M1}/M1_softbin",
    "base": f"{R}/w1_kaggle2/molgap-s1-ceiling-w1-kaggle2/base", "recycle": f"{R}/w1_kaggle2/molgap-s1-ceiling-w1-kaggle2/recycle",
    "tri": f"{R}/w1_kaggle1/molgap-s1-ceiling-w1-kaggle1/tri", "tri_recycle": f"{R}/w1_kaggle1/molgap-s1-ceiling-w1-kaggle1/tri_recycle",
    "l1head": f"{R}/w1_kaggle3/molgap-s1-ceiling-w1-kaggle3/l1head", "reg": f"{R}/w1_kaggle3/molgap-s1-ceiling-w1-kaggle3/reg",
    "fine": f"{R}/local/fine/fine", "half": f"{R}/local/half/half", "half_fine": f"{R}/local/half_fine/half_fine",
    "base_s43": f"{R}/retrieved_w2/molgap-s1-ceiling-w2-seed43/molgap-s1-ceiling-w2-seed43/base",
    "fine_s43": f"{R}/retrieved_w2/molgap-s1-ceiling-w2-seed43/molgap-s1-ceiling-w2-seed43/fine",
}
# recorded per-row ABSOLUTE dev errors (eV, dev order) for the reproduction check
SUB = "D:/molgap-artifacts/tgt-sub20m-500k-20261208"
D3 = "D:/molgap-artifacts/tgt-demol-3d-500k-20261205/stage3_kaggle_output/tgt_demol3d_s3_500k"
REFERENCE = {"m1_molmean": "c1_m1_500k.npy", "base": "c1_base.npy", "fine": "c1_fine.npy", "l1head": "c1_l1head.npy",
             "recycle": "c1_recycle.npy", "reg": "c1_reg.npy"}
EVIDENCE = ("front+back trained by the 500K engine on Cohort role=train = fixed shards 0000-0009 = source_idx "
            "[0,500000); checkpoint identity has rows=null, dev_rows=null (full cohort); never saw [500000,550000) "
            "or [600000,650000)")


def entry(path):
    return dict(path=path, sha256=C.sha256_file(path), size=C.Path(path).stat().st_size)


def family_members():
    """sub20m (U1, S3 x3) and DeMol3D D3_full (s42, s43): same row standard as the C1 members, see DESIGN.md."""
    import json as j
    out = []
    ev_sub = ("train_sub20m.py:328 load_data -> engine.py:219-225 Cohort role=train (sidecar.py:82 FIXED_SHA, :84 first_shard 0, :97 "
              "source_idx order) = fixed shards 0000-0009 = [0,500000); identity rows=null; inference pure 2D (to_device_pure2d)")
    ev_d3 = ("stage3_train.py load_data -> D3 engine.py:229-233 Cohort role=train (D3 sidecar.py:81 FIXED_SHA, :95-96 role/limit, "
             ":117 source_idx order) = [0,500000); stage 2 uses the same load_data; inference to_device_pure2d (eval_gates.py:152,184,199)")
    runs = {
        "u1_unified": dict(arm="U1_unified_loop", dir=f"{SUB}/retrieved_wave2/resume2/sub20m_500k/U1_unified_loop", front=None),
        "s3_smallA_bigB": dict(arm="S3_smallA_bigB", dir=f"{SUB}/retrieved_wave2/wave2_s3/sub20m_500k/S3_smallA_bigB",
                               front=f"{SUB}/retrieved_wave1/wave1b/sub20m_500k/S1_smallA/final_ema.pt"),
        "s3_smallA_bigB_sigma020": dict(arm="S3_smallA_bigB_sigma020", dir=f"{SUB}/retrieved_wave2/wave2_s3/sub20m_500k/S3_smallA_bigB_sigma020",
                                        front=f"{SUB}/retrieved_wave1/wave1b/sub20m_500k/S1_smallA/final_ema.pt"),
        "s3_A1_M2": dict(arm="S3_A1_M2", dir=f"{SUB}/retrieved_wave2/wave2_s3_a1/sub20m_500k/S3_A1_M2",
                         front=f"{SUB}/retrieved_wave1/wave1a/sub20m_500k/A1_bigA_tri/final_ema.pt")}
    for name, r in runs.items():
        back = entry(f"{r['dir']}/final_ema.pt")
        gate = j.loads(C.Path(f"{r['dir']}/gate3_exrbf.json").read_text(encoding="utf-8"))
        assert gate["final_ema_sha256"] == back["sha256"], name
        spec = dict(arm=r["arm"], back_ckpt=back["path"], front_ckpt=r["front"])
        front = dict(name=name, arch=r["arm"], ckpt=r["front"] or back["path"], sha256=C.sha256_file(r["front"] or back["path"]))
        if r["front"]:
            assert gate["front_ckpt_sha256"] == front["sha256"], name
        out.append(dict(name=f"{name}", family="sub20m", spec=spec, front=front,
                        back=dict(kind=r["arm"], ckpts=[back["path"]], sha256=[back["sha256"]]),
                        reference=dict(file=f"{r['dir']}/dev_predictions.npz", key="pred_k1_eV"), secondary=False,
                        pair=f"{r['arm']}|{r['arm']}", rows_evidence=ev_sub,
                        original_dev_mae_meV=gate["mae_k1_single_meV"]))
    m1 = entry(M1_FILE)
    for seed in (42, 43):
        d = f"{D3}/seed{seed}/D3_full"
        back = entry(f"{d}/final_ema.pt")
        out.append(dict(name=f"d3full_s{seed}@m1_molmean", family="d3",
                        spec=dict(back_ckpt=back["path"]), front=dict(name="m1_molmean", arch="base", ckpt=M1_FILE, sha256=m1["sha256"]),
                        back=dict(kind="D3_full", ckpts=[back["path"]], sha256=[back["sha256"]]),
                        reference=dict(file=f"{d}/dev_predictions.npz", key="k1_single"), secondary=False,
                        pair="m1_molmean|D3_full", rows_evidence=ev_d3))
    return out


def main():
    c1 = entry(C1)
    members = []
    for name, directory in FRONTS.items():
        ckpt = f"{directory}/final_ema.pt"
        front = entry(ckpt)
        saved = C._load(ckpt)
        front.update(name=name, arch=C.front_arch(saved), identity_arm=saved["identity"]["arm"],
                     identity_rows=saved["identity"].get("rows"), ckpt=ckpt)
        members.append(dict(name=f"c1@{name}", front=front, back=dict(kind="c1", ckpts=[C1], sha256=[c1["sha256"]]),
                            reference=REFERENCE.get(name), secondary=False, rows_evidence=EVIDENCE, pair=f"{name}|C1"))
    seeds = [f"{SOUP}/s{s}/C1_exrbf_frozen/final_ema.pt" for s in (42, 43, 44, 45)]
    fine = next(m["front"] for m in members if m["name"] == "c1@fine")
    members.append(dict(name="soup@fine", front=dict(fine), back=dict(kind="soup", ckpts=seeds,
                        sha256=[C.sha256_file(p) for p in seeds]),
                        reference="c1fine_soup.npy", secondary=False, pair="fine|C1",
                        rows_evidence=EVIDENCE + "; soup = mean of float tensors of 4 C1-on-fine seeds (c1_soup.py)"))
    members += family_members()
    payload = dict(version=1, back_c1=c1, recorded_dir=str(C.RECORDED),
                   excluded="teacher (3.25M rows), m1_full, foldB, c1_crossfit, c1_control, c1_mirror_*, n250k, n100k",
                   members=members)
    (C.HERE / "members.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for m in members:
        if "front" in m:
            print(m["name"], m["front"]["arch"], m["front"].get("identity_arm"), m["front"]["sha256"][:12], m.get("reference"))


if __name__ == "__main__":
    main()
