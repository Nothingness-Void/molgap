"""Compact PCQM training-prefix storage with CPU-derived GPU batch bounds."""

import ctypes
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from molgap.training_reproducibility import sha256_file

ROWS = 3_250_000
FORMAT = "molgap-pcqm-325m-minustail-packed-v1"
MADV_DONTNEED = 4
STORE_NAME = "pcqm_325m_minustail_store.pt"


def training_store_path(path):
    path = Path(path).resolve(strict=True)
    if path.name != STORE_NAME or {"official_valid", "test_dev", "test_challenge"}.intersection(path.parts):
        raise ValueError(f"Expected the packed minus-tail training store: {path}")
    return path


def stream_tensor(value, device):
    """Copy mapped bytes using bounded blocking transfers at startup."""
    if device.type == "cpu":
        return value.clone()
    if not sys.platform.startswith("linux") or not value.numel():
        return value.to(device, copy=True, memory_format=torch.contiguous_format)

    output = torch.empty(value.shape, dtype=value.dtype, device=device)
    libc = ctypes.CDLL(None, use_errno=True)
    page = os.sysconf("SC_PAGESIZE")
    # Compact edge indices are laid out as (2, E). Slice each row separately.
    stripes = ((value, output),) if value.is_contiguous() else zip(value, output)
    for src, dst in stripes:
        row_bytes = src.nbytes // len(src)
        block_rows = max(1, (64 << 20) // row_bytes)
        for start in range(0, len(src), block_rows):
            block = src[start:start + block_rows]
            dst[start:start + block_rows].copy_(block)
            first = ((block.data_ptr() + page - 1) // page) * page
            last = ((block.data_ptr() + block.nbytes) // page) * page
            if first < last and libc.madvise(ctypes.c_void_p(first), ctypes.c_size_t(last - first), MADV_DONTNEED):
                raise OSError(ctypes.get_errno(), "madvise(MADV_DONTNEED) on mapped store failed")
    return output


class Packed325MStore:
    def __init__(self, store_pt, manifest_path=None, device="cuda", max_rows=None, verify_sha=True):
        store_pt = training_store_path(store_pt)
        if manifest_path is None:
            manifest_path = store_pt.with_name("bundle_manifest.json")
            if not manifest_path.is_file():
                manifest_path = store_pt.parent / "kaggle_dataset" / manifest_path.name
        self.manifest = json.loads(Path(manifest_path).read_bytes())
        if (self.manifest["format"] != FORMAT or self.manifest["rows"] != ROWS
                or self.manifest["source_idx_start"] != 0 or self.manifest["source_idx_stop"] != ROWS
                or self.manifest["shards"] != 65 or self.manifest["tail_holdout_excluded"] is not True):
            raise ValueError("Manifest does not describe the authorized 3.25M training store")
        self.store_sha256 = self.manifest["store_pt_sha256"]
        if verify_sha and sha256_file(store_pt) != self.store_sha256:
            raise ValueError("Packed store SHA-256 mismatch")
        self.num_graphs = ROWS if max_rows is None else max_rows
        if not 1 <= self.num_graphs <= ROWS:
            raise ValueError(f"max_rows must be in [1, {ROWS}]")

        self.device = torch.device(device)
        packed = torch.load(store_pt, weights_only=True, map_location="cpu", mmap=True)
        for name in ("node_ptr", "edge_ptr"):
            pointer = packed[name]
            if (pointer.dtype != torch.int64 or pointer.shape != (ROWS + 1,)
                    or int(pointer[0]) != 0):
                raise ValueError(f"Invalid packed tensor {name}")
        nodes, edges = int(packed["node_ptr"][-1]), int(packed["edge_ptr"][-1])
        schema = {
            "all_x": ((nodes, 9), torch.uint8),
            "all_edge_index": ((2, edges), torch.int16),
            "all_edge_attr": ((edges, 3), torch.uint8),
            "all_y": ((ROWS,), torch.float32),
            "all_pos": ((nodes, 3), torch.float32),
            "all_valid": ((ROWS,), torch.bool),
        }
        for name, (shape, dtype) in schema.items():
            if packed[name].shape != shape or packed[name].dtype != dtype:
                raise ValueError(f"Invalid packed tensor {name}")

        stop = self.num_graphs + 1
        self.node_ptr_cpu = packed["node_ptr"][:stop].clone()
        self.edge_ptr_cpu = packed["edge_ptr"][:stop].clone()
        if (torch.diff(self.node_ptr_cpu).le(0).any() or torch.diff(self.edge_ptr_cpu).lt(0).any()
                or int(self.node_ptr_cpu[-1]) > nodes or int(self.edge_ptr_cpu[-1]) > edges):
            raise ValueError("Invalid packed pointer offsets")
        self.num_nodes = int(self.node_ptr_cpu[-1])
        self.num_edges = int(self.edge_ptr_cpu[-1])
        self.node_ptr_gpu = self.node_ptr_cpu.to(self.device)
        self.edge_ptr_gpu = self.edge_ptr_cpu.to(self.device)
        self.all_x = stream_tensor(packed["all_x"][:self.num_nodes], self.device)
        self.all_edge_index = stream_tensor(packed["all_edge_index"][:, :self.num_edges], self.device)
        self.all_edge_attr = stream_tensor(packed["all_edge_attr"][:self.num_edges], self.device)
        self.all_y = stream_tensor(packed["all_y"][:self.num_graphs], self.device)
        self.all_pos = stream_tensor(packed["all_pos"][:self.num_nodes], self.device)
        self.all_valid = stream_tensor(packed["all_valid"][:self.num_graphs], self.device)
        self.device_bytes = sum(t.nbytes for t in (
            self.node_ptr_gpu, self.edge_ptr_gpu, self.all_x, self.all_edge_index,
            self.all_edge_attr, self.all_y, self.all_pos, self.all_valid))

    def build_batch(self, rows_cpu, rows_gpu, arange_gpu, *, include_geometry=True):
        """Match GPTrans-T's prepared layout without reading a GPU scalar."""
        size = rows_cpu.numel()
        graphs = arange_gpu[:size]
        node_counts_cpu = self.node_ptr_cpu[rows_cpu + 1] - self.node_ptr_cpu[rows_cpu]
        edge_counts_cpu = self.edge_ptr_cpu[rows_cpu + 1] - self.edge_ptr_cpu[rows_cpu]
        nodes, width, edges = int(node_counts_cpu.sum()), int(node_counts_cpu.max()), int(edge_counts_cpu.sum())

        node_start = self.node_ptr_gpu[rows_gpu]
        node_counts = self.node_ptr_gpu[rows_gpu + 1] - node_start
        ptr = torch.zeros(size + 1, dtype=torch.long, device=self.device)
        torch.cumsum(node_counts, 0, out=ptr[1:])
        batch = torch.repeat_interleave(graphs, node_counts, output_size=nodes)
        local_node = torch.arange(nodes, device=self.device) - ptr[:-1].index_select(0, batch)
        global_node = node_start.index_select(0, batch) + local_node

        edge_start = self.edge_ptr_gpu[rows_gpu]
        edge_counts = self.edge_ptr_gpu[rows_gpu + 1] - edge_start
        edge_ptr = torch.zeros_like(ptr)
        torch.cumsum(edge_counts, 0, out=edge_ptr[1:])
        edge_graph = torch.repeat_interleave(graphs, edge_counts, output_size=edges)
        local_edge = torch.arange(edges, device=self.device) - edge_ptr[:-1].index_select(0, edge_graph)
        global_edge = edge_start.index_select(0, edge_graph) + local_edge
        edge_index = self.all_edge_index.index_select(1, global_edge).long()
        result = SimpleNamespace(
            x=self.all_x.index_select(0, global_node).long(),
            edge_index=edge_index + ptr[:-1].index_select(0, edge_graph).unsqueeze(0),
            edge_attr=self.all_edge_attr.index_select(0, global_edge).long(),
            batch=batch,
            ptr=ptr,
            random_walk_pe=None,
            y=self.all_y.index_select(0, rows_gpu),
            num_graphs=size,
            execution_layout={
                "batch_size": size,
                "max_nodes": width,
                "mask": torch.arange(width, device=self.device)[None, :] < node_counts[:, None],
                "flat_index": batch * width + local_node,
                "edges": (edge_graph, edge_index[0], edge_index[1]),
            },
        )
        if include_geometry:
            result.pos = self.all_pos.index_select(0, global_node)
            result.valid_mol = self.all_valid.index_select(0, rows_gpu)
        return result
