"""Build the hand-over folder: build_bundle.py --out DIR. Writes molgap_front43_bundle.zip and run_front43.ipynb.

Contents: committed source, fixed rows [0, 550000), DFT sidecars for the same rows, the two seed-43 fronts and the M2 start.
"""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = Path("D:/molgap-artifacts")
FRONTS = ART / "stage1-ceiling-push-20261211/retrieved_w2/molgap-s1-ceiling-w2-seed43/molgap-s1-ceiling-w2-seed43"
SOURCE = ["src/molgap", f"experiments/{HERE.name}", "experiments/pcqm_stage1_ceiling_push_20261211/arms.py",
          "experiments/pcqm_polar_h_replicate_500k_20261216/polar_chain.py"]
SOURCE += [f"experiments/pcqm_tgt_stage3_exrbf_500k_20261206/{n}" for n in ("exrbf_train.py", "infer_diag.py", "runtime.py", "train_config.json")]
SOURCE += [f"experiments/pcqm_tgt_neural_dist_500k_20261204/{n}" for n in
           ("engine.py", "models.py", "sidecar.py", "eval_gates.py", "noise.py", "train_config.json")]
PINNED = {"data/front_fine_s43.pt": "9024144be8fd9254205430f2aed72ad594b508e532f1447b7a6a958eebd05efa",
          "data/front_base_s43.pt": "a1904a6ff1a0badb79a8f8a990f6ccf2d860708e189916528dcd3c6554cbc08a",
          "data/m2.pt": "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68"}


def files():
    fixed, train, dev = (ART / n for n in ("stage1b-matched-500k-20261202/fixed", "dft_sidecar_500k_v3_20261121",
                                          "dft_dev_sidecar_500k_550k_20261123"))
    manifest = json.loads((fixed / "manifest.json").read_text(encoding="utf-8"))
    if max(s["source_idx_max"] for s in manifest["geometry_shards"]) != 549_999:
        raise ValueError("Fixed data must stop at row 549,999")
    out = {"data/fixed/manifest.json": fixed / "manifest.json", "data/sidecar/train_manifest.json": train / "manifest.json",
           "data/sidecar/dev_manifest.json": dev / "manifest.json", "data/front_fine_s43.pt": FRONTS / "fine/final_ema.pt",
           "data/front_base_s43.pt": FRONTS / "base/final_ema.pt",
           "data/m2.pt": ART / "tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"}
    out.update({f"data/fixed/{s['file']}": fixed / s["file"] for s in manifest["geometry_shards"]})
    for folder in (train, dev):
        out.update({f"data/sidecar/{p.name}": p for p in sorted(folder.glob("shard_*.pt"))})
    for name in subprocess.check_output(["git", "ls-files", *SOURCE], cwd=ROOT, text=True).splitlines():
        out[name] = ROOT / name
    return out


def notebook():
    def cell(kind, text):
        extra = {} if kind == "markdown" else dict(execution_count=None, outputs=[])
        return dict(cell_type=kind, metadata={}, source=text.strip("\n").splitlines(keepends=True), **extra)

    cells = [
        cell("markdown", """
# 前半段种子 43 配对训练
1. 菜单“代码执行程序 → 更改运行时类型”，选 **A100**；没有就选 L4 或 T4。两部分必须用同一种显卡。
2. 菜单“代码执行程序 → 全部运行”，同意挂载云端硬盘。
3. 保持页面开着。看到 `ALL DONE` 后，把 `results.zip` 发回来。

断线后重新连接**同一种显卡**，再点“全部运行”，会从最近一轮接着跑。看到 `STOP:` 就照它说的做。请不要改代码。
"""),
        cell("code", """
# 第 1 步：挂载云端硬盘，解开数据包
from google.colab import drive
drive.mount('/content/drive')
import glob, os, shutil, subprocess, zipfile
found = glob.glob('/content/drive/MyDrive/molgap_front43/molgap_front43_bundle.zip') or \\
        glob.glob('/content/drive/MyDrive/**/molgap_front43_bundle.zip', recursive=True)
assert found, '没找到数据包：请先把共享文件夹“添加快捷方式到云端硬盘”，放在“我的云端硬盘”下'
if not os.path.exists('/content/bundle/SHA256SUMS'):
    shutil.copy(found[0], '/content/bundle.zip')
    zipfile.ZipFile('/content/bundle.zip').extractall('/content/bundle')
    os.remove('/content/bundle.zip')
!pip install -q torch-geometric==2.6.1 ogb==1.3.6
RUN = '/content/bundle/experiments/%s/run_pair.py'
OUT = '/content/drive/MyDrive/molgap_front43_results'
print('第 1 步完成')
""" % HERE.name),
        cell("code", """
# 第 2 步：检查文件和显卡，并试跑几分钟
!python -u {RUN} --out {OUT} --check
assert _exit_code == 0, '检查没通过，请把上面的文字发回来'
"""),
        cell("code", """
# 第 3 步：正式训练，两部分各 20 轮；每行 TRAIN_LOG 是一轮，epoch 到 20 即一部分结束
!python -u {RUN} --out {OUT}
assert _exit_code == 0, '训练中断：再点一次“全部运行”即可接着跑'
""")]
    return dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="A100", provenance=[]),
                kernelspec=dict(name="python3", display_name="Python 3")), nbformat=4, nbformat_minor=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if subprocess.check_output(["git", "status", "--porcelain", *SOURCE], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit the source first")
    sums = []
    with zipfile.ZipFile(out / "molgap_front43_bundle.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in files().items():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if PINNED.get(name, digest) != digest:
                raise ValueError(f"{path} is not the accepted file")
            archive.write(path, name)
            sums.append(f"{digest}  {name}\n")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        archive.writestr("SOURCE_COMMIT", commit)
        archive.writestr("SHA256SUMS", "".join(sums))
    (out / "run_front43.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(sums), "files", (out / "molgap_front43_bundle.zip").stat().st_size / 1e9, "GB", commit.strip())


if __name__ == "__main__":
    main()
