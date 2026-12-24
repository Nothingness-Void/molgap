"""The shared 500K distance-front / Gap-back chain: stages "pretrain" (M2), "front" (M1) and "back" (C1).

Run it with molgap.front_back.run.run() or .main(); a new experiment subclasses a task from .tasks.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA starts
