"""CPU checks for the registered DeMol update, checkpoints and large graph contract."""
from dataclasses import replace
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from molgap.demol_cin import DeMolCIN, _CellDataset
from molgap.family_training_data import TrainingData
from molgap.family_training_kernel import FamilyKernel
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_outputs import export_checkpoint_aliases
from molgap.family_training_runner import _state_fingerprint, read_recipe
from molgap.family_training_session import FamilyTrainingSession
from molgap.gptrans_execution_tuning import ExecutionTuning
from molgap.training_reproducibility import atomic_torch_save, configure_fp32_determinism

HERE = Path(__file__).resolve().parent


def run_update(recipe, data, output, *, pause=False, restore=None):
    output.mkdir()
    configure_fp32_determinism(42)
    kernel = FamilyKernel(recipe, output, device="cpu")
    tuning = ExecutionTuning(training_workers=0, independent_models=1)
    loaders = FamilyLoaders(recipe, data, tuning)
    session = FamilyTrainingSession(kernel, loaders,
        checkpoint=lambda _, state: atomic_torch_save(output / "last_checkpoint.pt", state),
        selected=lambda _, __, state, ___: atomic_torch_save(output / "selected_model.pt", state),
        pass_finished=lambda *_: None)
    if restore is not None:
        session.load_state_dict(restore)
    with patch("molgap.gptrans_execution_backend.prepare_layout", side_effect=AssertionError("Unused GPTrans layout")):
        if not pause:
            batch = next(iter(loaders.dev()))
            kernel.model.eval()
            with torch.no_grad():
                reference = kernel.forward(batch)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    pred = kernel.forward(batch)
                    assert pred.dtype == torch.float32 and torch.equal(pred, reference)
        assert session.run(should_pause=(lambda: True) if pause else None).status == ("paused" if pause else "complete")
        observed = torch.load(output / "last_checkpoint.pt", weights_only=True)
        export_checkpoint_aliases(output)
        assert (output / "last.pt").read_bytes() == (output / "last_checkpoint.pt").read_bytes()
        if not pause:
            assert (output / "best.pt").read_bytes() == (output / "selected_model.pt").read_bytes()
        else:
            assert not (output / "best.pt").exists()
        assert all(p.dtype == torch.float32 for p in kernel.model.parameters())
        assert all(value.dtype == torch.float32 for value in observed["ema"].values())
    session.close()
    return observed


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    benchmark_path = HERE / "kaggle_bench/benchmark.py"
    model_source = (HERE.parents[1] / "src/molgap/demol_cin.py").read_text(encoding="utf-8")
    copied = benchmark_path.read_text(encoding="utf-8").split("# BEGIN repository DeMol source\n")[1]
    assert copied.split("\n# END repository DeMol source")[0] == model_source.split(
        "from __future__ import annotations\n", 1)[1].lstrip("\n").split("\n\ndef construct_family_model(", 1)[0]
    benchmark = runpy.run_path(str(benchmark_path))
    verify_large, make_graph, cycle = (benchmark[name] for name in ("verify_large", "make_graph", "cycle"))
    print(json.dumps(verify_large(torch.device("cpu"), "fp16"), allow_nan=False))
    _, frozen = read_recipe(HERE / "recipe_fixed_b256_fp16.json")
    graph = make_graph(3, cycle(0, 3))
    graph.source_idx = torch.tensor([0])
    train = _CellDataset([graph] * 1024)
    dev = _CellDataset([graph])
    data = TrainingData(train, dev, frozen.dataset.manifest_sha256, 1024, 1, 0, 0, 5.4, 1.2)
    for batch_size, precision in ((128, "fp32"), (256, "fp16"), (512, "bf16")):
        recipe = replace(frozen, train_rows=batch_size * 2, development_rows=1,
                         torch_version=str(torch.__version__).split("+")[0], batch_size=batch_size,
                         optimizer_steps=2, checkpoint_every=1, finite_check_every=1, precision=precision)
        # Keep the declared row count exact while sharing the packed CPU tensors.
        view = replace(data, train=torch.utils.data.Subset(train, range(recipe.train_rows)),
                       train_rows=recipe.train_rows)
        with TemporaryDirectory(dir=HERE) as scratch, patch(
            "molgap.family_training_kernel.load_family_model",
            side_effect=lambda *_: (DeMolCIN(16, 16, 16, 16, num_layers=2, drop_path=.1), {}),
        ):
            output = Path(scratch)
            uninterrupted = run_update(recipe, view, output / "uninterrupted")
            paused = run_update(recipe, view, output / "paused", pause=True)
            resumed = run_update(recipe, view, output / "resumed", restore=paused)
        assert _state_fingerprint(uninterrupted) == _state_fingerprint(resumed)
        assert ("grad_scaler" in resumed["cursor"]) == (precision == "fp16")
        print(f"{precision} batch {batch_size}: 2 updates, atomic checkpoint, exact pause/resume, FP32 eval")


if __name__ == "__main__":
    main()
