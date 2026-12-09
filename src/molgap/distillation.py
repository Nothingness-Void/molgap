"""Torch-free compatibility re-exports for experiment scripts.

The GPS embedding-teacher distillation helpers are archived at git tag
pre-infra-slim-20261209.
"""
from .common.io import atomic_json_write, atomic_torch_save

__all__ = ["atomic_json_write", "atomic_torch_save"]
