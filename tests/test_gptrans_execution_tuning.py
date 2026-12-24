"""CPU synthetic integration; no MolGap model, cache, weights or role is loaded."""
from dataclasses import replace

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from molgap.gptrans_execution_backend import PreparedLoader
from molgap.gptrans_execution_tuning import ExecutionTuning, PreparedDevelopmentCache


def graphs(rows=130):
    return [Data(x=torch.tensor([[i % 3]], dtype=torch.long),
                 edge_index=torch.empty((2, 0), dtype=torch.long),
                 edge_attr=torch.empty((0, 1), dtype=torch.long),
                 y=torch.tensor([i / 1000.]), source_idx=torch.tensor([100000 + i]))
            for i in range(rows)]


def source(data):
    return PreparedLoader(DataLoader(data, batch_size=128, shuffle=False,
                                    generator=torch.Generator().manual_seed(314159)))


def test_cache_reuses_prepared_batches_and_isolates_pyg_device_transfer():
    cache = PreparedDevelopmentCache(source(graphs()), rows=130, batch_size=128, max_bytes=100000)
    first = list(cache)
    assert [b.num_graphs for b in first] == [128, 2]
    assert cache.stats['cold_passes'] == 1
    assert cache.batches is not None
    first[0].to('meta')
    second = list(cache)
    assert second[0].x.device.type == 'cpu'
    assert second[0].execution_layout['flat_index'].device.type == 'cpu'
    assert second[0].source_idx.tolist() == list(range(100000, 100128))
    assert cache.stats['warm_passes'] == 1
    cache.clear()
    assert cache.batches is None and cache.stats['cached_tensor_storage_bytes'] == 0


def test_cache_overflow_streams_complete_role_and_reports_fallback():
    cache = PreparedDevelopmentCache(source(graphs()), rows=130, batch_size=128, max_bytes=1)
    assert sum(b.num_graphs for b in cache) == 130
    assert cache.batches is None and cache.disabled_reason == 'tensor_storage_budget_exceeded'
    assert sum(b.num_graphs for b in cache) == 130
    assert cache.stats['cold_passes'] == 2 and cache.stats['warm_passes'] == 0


def test_interrupted_pass_is_not_published():
    cache = PreparedDevelopmentCache(source(graphs()), rows=130, batch_size=128, max_bytes=100000)
    iterator = iter(cache)
    next(iterator)
    with pytest.raises(ValueError, match='Concurrent'):
        next(iter(cache))
    iterator.close()
    assert cache.batches is None and not cache.busy
    assert sum(b.num_graphs for b in cache) == 130
    assert cache.batches is not None


@pytest.mark.parametrize('kind', ['order', 'count', 'batch'])
def test_cache_rejects_changed_rows_or_batch(kind):
    data = graphs()
    rows, physical = 130, 128
    if kind == 'order':
        data[0].source_idx.fill_(100001)
    elif kind == 'count':
        rows = 131
    else:
        physical = 64
    with pytest.raises(ValueError, match='row|batch|incomplete'):
        list(PreparedDevelopmentCache(source(data), rows=rows, batch_size=physical, max_bytes=100000))


@pytest.mark.parametrize('field,value', [
    ('cpu_threads', True), ('training_workers', -1), ('total_cpu_budget', 1),
])
def test_resource_validation_fails_closed(field, value):
    with pytest.raises(ValueError):
        replace(ExecutionTuning(), **{field: value})


def test_cache_rejects_invalid_role_offset():
    with pytest.raises(ValueError):
        PreparedDevelopmentCache([], rows=130, batch_size=128, max_bytes=100000,
                                 source_start=-1)
