"""Old import paths stay aliases of the moved modules, so retained checkpoints and pickles still load."""
import importlib
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOVED = {
    "molgap.gptrans": "molgap.models.gptrans",
    "molgap.model_substrate": "molgap.models.substrate",
    "molgap.packed_graph_dataset": "molgap.data.packed_graph",
    "molgap.pcqm_fixed_records": "molgap.data.fixed_records",
    "molgap.family_training_core": "molgap.training.core",
    "molgap.family_training_state": "molgap.training.state",
    "molgap.family_training_session": "molgap.training.session",
}


@pytest.mark.parametrize("old,new", MOVED.items())
def test_old_path_is_the_moved_module_and_keeps_historical_pickle_names(old, new):
    legacy = importlib.import_module(old)
    implementation = importlib.import_module(new)
    assert legacy is implementation
    owned = [value for value in vars(implementation).values() if getattr(value, "__module__", None) == old]
    assert owned, "moved definitions must still report their original module"
    for value in owned:
        assert pickle.loads(pickle.dumps(value)) is value
        legacy_global = f"c{old}\n{value.__name__}\n.".encode("ascii")
        assert pickle.loads(legacy_global) is value


@pytest.mark.parametrize("new_first", [False, True])
def test_fresh_interpreter_imports_stay_lazy_and_aliased_in_both_orders(tmp_path, new_first):
    code = f"""
import importlib, sys
import molgap.models, molgap.data, molgap.training
for name in ('torch', 'torch_geometric', 'molgap.experiment_cli', 'molgap.models.gptrans',
             'molgap.training.core', 'molgap.training.state', 'molgap.data.packed_graph'):
    assert name not in sys.modules, name
assert 'PackedGraphDataset' in dir(molgap.data)
for old, new in {MOVED!r}.items():
    first, second = (new, old) if {new_first!r} else (old, new)
    assert importlib.import_module(first) is importlib.import_module(second), old
assert 'molgap.experiment_cli' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_packed_dataset_loads_once_caches_and_drops_geometry_for_topology(monkeypatch):
    import torch
    from torch_geometric.data import Data, InMemoryDataset
    from molgap.data import packed_graph

    graphs = [Data(x=torch.tensor([[i]]), y=torch.tensor([float(i)]), pos=torch.ones((1, 3))) for i in (1, 2)]
    payload = InMemoryDataset.collate(graphs)
    calls = []
    monkeypatch.setattr(packed_graph, "torch_load_compat",
                        lambda path, **kwargs: calls.append((path, kwargs)) or payload)
    path = Path("synthetic-not-opened.pt")
    dataset = packed_graph.PackedGraphDataset(path, mmap=True)
    assert calls == [(path, {"map_location": "cpu", "weights_only": False, "mmap": True})]
    assert len(dataset) == 2 and torch.equal(dataset.get(0).x, graphs[0].x)
    cached = dataset._data_list[0]
    assert dataset.get(0).x.data_ptr() == cached.x.data_ptr() and dataset._data_list[0] is cached
    assert torch.equal(pickle.loads(pickle.dumps(dataset)).get(1).x, graphs[1].x)
    assert dataset.topology_only() is dataset
    assert not [name for name in packed_graph.TOPOLOGY_EXCLUDED_FIELDS if name in dataset._data]
    assert "x" in dataset._data and dataset._data_list is None
