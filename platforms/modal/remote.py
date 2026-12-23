"""The deployed Modal app (a library: adapter.py deploys it and spawns `train` with per-job GPU, CPU, memory and timeout).

The image holds only dependencies, pinned to the local training versions except Python (3.11: the builder refuses 3.10); each job's source is the
`git archive` tar in its own job directory, so a preempted job restarts on the same code. No credential goes into the image."""
import sys
import tarfile
import tempfile
from pathlib import Path

import modal

APP, FUNCTION = "molgap-modal", "train"
jobs = modal.Volume.from_name("molgap-jobs", create_if_missing=True)
data = modal.Volume.from_name("molgap-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("torch_geometric==2.6.1", "numpy==1.26.4", "pandas==2.3.3", "ogb==1.3.6", "rdkit==2025.3.5", "psutil")
         .pip_install("pyg_lib==0.5.0", "torch_scatter==2.1.2", "torch_sparse==0.6.18", "torch_cluster==1.6.3",
                      find_links="https://data.pyg.org/whl/torch-2.7.0+cu128.html"))
app = modal.App(APP)


@app.function(image=image, volumes={"/jobs": jobs, "/data": data}, gpu="T4", retries=0, max_containers=1, scaledown_window=2)
def train(job: dict) -> dict:
    jobs.reload()
    job_dir = Path("/jobs") / job["job_id"]
    source = Path(tempfile.mkdtemp(prefix="molgap-source-"))
    with tarfile.open(job_dir / "source.tar") as archive:
        archive.extractall(source)
    sys.path.insert(0, str(source / "platforms/modal"))
    from worker import run_job
    return run_job(job_dir, source, "/data", job, commit=jobs.commit)
