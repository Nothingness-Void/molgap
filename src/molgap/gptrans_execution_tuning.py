"""Default accelerated GPTrans run scope; no job launch or runtime authority.
Cached tensors are borrowed read-only on CPU; PyG device transfer uses a fresh
storage wrapper, so .to() cannot move the retained cache to the accelerator.
"""
from copy import copy
from dataclasses import asdict, dataclass

import torch

from .common.wire import canonical_fingerprint
from .gptrans_execution_hotpath import development_cpu_view


@dataclass(frozen=True)
class ExecutionTuning:
    cpu_threads: int = 1
    training_workers: int = 1
    development_workers: int = 0
    independent_models: int = 2
    total_cpu_budget: int = 4
    development_cache_bytes: int = 256 * 1024 * 1024
    cache_development: bool = True
    selective_transfers: bool = True
    cache_ema_plan: bool = True
    reuse_weight_backup: bool = True
    reuse_loaded_datasets: bool = True

    def __post_init__(self):
        for name in ("cpu_threads", "independent_models", "total_cpu_budget", "development_cache_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Positive integer required: " + name)
        for name in ("training_workers", "development_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError("Nonnegative worker count required: " + name)
        for name in ("cache_development", "selective_transfers", "cache_ema_plan",
                     "reuse_weight_backup", "reuse_loaded_datasets"):
            if getattr(self, name) is not True:
                raise ValueError("Live shared training requires accelerated execution: " + name)
        # Workers are single-threaded by PyTorch; both persistent pools can live
        # concurrently. This is a declared process budget, not CPU utilization.
        demand = self.independent_models * (
            self.cpu_threads + self.training_workers + self.development_workers)
        if demand > self.total_cpu_budget:
            raise ValueError("Declared aggregate CPU budget exceeded")

    @property
    def identity(self):
        return canonical_fingerprint(asdict(self))

    def environment(self):
        return {name: str(self.cpu_threads) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def _cpu_storage_bytes(batch):
    seen = set()
    def count(value):
        if torch.is_tensor(value):
            if value.device.type != "cpu":
                raise ValueError("Development cache permits CPU tensors only")
            storage = value.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if isinstance(value, dict):
            return sum(count(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(count(v) for v in value)
        return 0
    return count(batch.to_dict()) + count(getattr(batch, "_slice_dict", {})) + count(
        getattr(batch, "_inc_dict", {}))


class PreparedDevelopmentCache:
    """Publish only an exhausted, row-validated pass; overflow streams normally."""
    def __init__(self, source, *, rows, batch_size, max_bytes, source_start=100000,
                 retain_model_inputs=False, retain_random_walk_pe=False, extra_fields=()):
        if (type(rows) is not int or rows < 1 or type(max_bytes) is not int or max_bytes < 1
                or type(batch_size) is not int or batch_size < 1 or type(source_start) is not int or source_start < 0
                or type(retain_model_inputs) is not bool or type(retain_random_walk_pe) is not bool
                or (retain_random_walk_pe and not retain_model_inputs)):
            raise ValueError("Invalid cache rows, budget or physical batch")
        self.source = source
        self.rows, self.batch_size, self.max_bytes = rows, batch_size, max_bytes
        self.source_start = source_start
        self.retain_model_inputs = retain_model_inputs
        self.retain_random_walk_pe = retain_random_walk_pe
        self.extra_fields = tuple(extra_fields)
        self.batches = None
        self.busy = False
        self.disabled_reason = None
        self.stats = dict(cold_passes=0, warm_passes=0, cached_tensor_storage_bytes=0)

    def __iter__(self):
        if self.busy:
            raise ValueError("Concurrent development-cache iteration is forbidden")
        self.busy = True
        pending, size, cursor = [], 0, 0
        try:
            if self.batches is not None:
                self.stats["warm_passes"] += 1
                for batch in self.batches:
                    yield copy(batch)
                return
            self.stats["cold_passes"] += 1
            for batch in self.source:
                if self.retain_model_inputs:
                    batch = development_cpu_view(batch, retain_random_walk_pe=self.retain_random_walk_pe,
                                                 extra_fields=self.extra_fields)
                count = min(self.batch_size, self.rows - cursor)
                index = getattr(batch, "source_idx", getattr(batch, "row_index", None))
                if (count <= 0 or int(batch.num_graphs) != count or index is None
                        or not torch.equal(index.view(-1), torch.arange(
                            self.source_start + cursor, self.source_start + cursor + count))):
                    raise ValueError("Development cache row count/order changed")
                if self.disabled_reason is None:
                    measured = _cpu_storage_bytes(batch)
                    size += measured
                    if size > self.max_bytes:
                        pending.clear()
                        self.disabled_reason = "tensor_storage_budget_exceeded"
                    else:
                        pending.append(batch)
                cursor += count
                # Data.__copy__ isolates the store mapping; tensors are not
                # duplicated. The owning GPU forward must not mutate CPU input.
                yield copy(batch)
            if cursor != self.rows:
                raise ValueError("Development cache pass is incomplete")
            if self.disabled_reason is None:
                self.batches = pending
                self.stats["cached_tensor_storage_bytes"] = size
        finally:
            self.busy = False

    def clear(self):
        self.batches = None
        self.stats["cached_tensor_storage_bytes"] = 0
