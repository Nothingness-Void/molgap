"""The loss and development metric of each stage. A new experiment subclasses one and passes it to run(task=...).

Construction order is part of the numbers: the pair head (and the back's distance input) come from the caller's RNG.
"""
import hashlib
import inspect
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from molgap.common.io import atomic_json_write
from molgap.gptrans_execution_hotpath import MODEL_FIELDS, development_cpu_view
from molgap.training_reproducibility import sha256_file

from .data import BIN_CENTERS, DEV_START, dense_positions, noisy_distances, pair_index, to_device, true_bins
from .model import HALF, ExpectedRBFDistanceInput, TGTNet, molecule_mean_ce, weight_hash


class Task:
    """run() builds it as Task(cfg, dev, norm, device) plus front/pretrained for the back.

    dev is a list-like of (cpu batch, rows), norm the (mean, std) of the train labels.
    """
    stage = None

    def __init__(self, cfg, dev, norm, device="cuda"):
        self.cfg, self.dev, self.norm, self.device = cfg, dev, norm, device

    def identity(self):
        out = dict(stage=self.stage, norm=list(self.norm))
        if type(self).__module__ != __name__:  # an experiment's subclass: a changed file must not resume
            source = Path(inspect.getfile(type(self))).read_bytes().replace(b"\r\n", b"\n")
            out["task_source_sha256"] = hashlib.sha256(source).hexdigest()
        return out

    def batches(self):
        for cpu, rows in self.dev:
            yield to_device(cpu, self.device), rows

    def finalize(self, engine):
        pass


class FrontTask(Task):
    """M1: 64-bin CE on all DFT pair distances, per-molecule mean. cfg["half"] builds the 3.0M front."""
    stage = "front"

    def __init__(self, cfg, dev, norm, device="cuda"):
        super().__init__(cfg, dev, norm, device)
        self.net = TGTNet("m1", cfg["init_seed"], HALF if cfg["half"] else None).to(device)
        # the stored half fronts carry their weights under "core."
        self.model = nn.ModuleDict(dict(core=self.net)) if cfg["half"] else self.net

    def loss(self, batch, rows, step):
        _, pair = self.net(batch)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        molmean, pairmean = molecule_mean_ce(self.net.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return molmean, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach())

    def evaluate(self):
        self.net.eval()
        total = torch.zeros(3, dtype=torch.float64, device=self.device)  # pairs below 8 A, their |error|, molecule CE
        molecules = 0
        for batch, _ in self.batches():
            _, pair = self.net(batch)
            g, i, j = pair_index(batch)
            distance, bins = true_bins(batch, g, i, j)
            logits = self.net.logits(pair, g, i, j)
            mode = BIN_CENTERS.to(logits.device)[logits.argmax(-1)]
            near = distance < 8.0
            ce = F.cross_entropy(logits, bins, reduction="none")
            count = torch.bincount(g, minlength=batch.num_graphs).clamp_min(1)
            per = torch.zeros(batch.num_graphs, device=self.device).index_add_(0, g, ce) / count
            total += torch.stack([near.sum(), (mode - distance).abs()[near].sum(), per.sum()]).double()
            molecules += batch.num_graphs
        pairs, error, ce = total.tolist()
        return dict(dev_mae_all=error / max(pairs, 1), dev_ce_molmean=ce / molecules)


class PretrainTask(Task):
    """M2: Gap L1 from noisy DFT distances plus lambda times the clean-distance CE."""
    stage = "pretrain"

    def __init__(self, cfg, dev, norm, device="cuda"):
        super().__init__(cfg, dev, norm, device)
        self.model = TGTNet("m2", cfg["init_seed"]).to(device)
        self.generator = torch.Generator(device=device)

    def loss(self, batch, rows, step):
        self.generator.manual_seed(self.cfg["seed"] * 1_000_003 + step)
        mask = batch.execution_layout["mask"]
        with torch.autocast(self.device.split(":")[0], enabled=False):
            noisy = noisy_distances(dense_positions(batch), mask.float(), self.cfg["noise_sigma"], self.generator,
                                    nu=self.cfg["noise_nu"], normalize=self.cfg["noise_normalize"])
        noisy = noisy * batch.valid_mol[:, None, None]  # molecules without DFT coordinates get no distance input
        gap, pair = self.model(batch, delta=self.model.dist_in(noisy, mask))
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() \
            / valid.sum().clamp_min(1.0)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        lam = getattr(self, "current_lambda", self.cfg["lambda_denoise"])
        return gap_l1 + lam * denoise, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())

    def evaluate(self):
        self.model.eval()
        errors = []
        for batch, _ in self.batches():
            dense = dense_positions(batch)
            gap, _ = self.model(batch, delta=self.model.dist_in(torch.cdist(dense, dense),
                                                                batch.execution_layout["mask"]))
            errors.append((gap.float() * self.norm[1] + self.norm[0] - batch.y).abs().cpu())
        return dict(dev_clean_dft_mae_meV=float(torch.cat(errors).mean()) * 1000.0)


class BackTask(Task):
    """C1: the pretrained back finetunes on a frozen front's bin probabilities (dropout stays on in the front)."""
    stage = "back"

    def __init__(self, cfg, dev, norm, device="cuda", *, front, pretrained, truth, data):
        super().__init__(cfg, dev, norm, device)
        self.front, self.model, self.truth, self.data = front.requires_grad_(False), pretrained, truth, data
        self.front_sha, self.init_sha = weight_hash(front), weight_hash(pretrained)
        pretrained.dist_in = ExpectedRBFDistanceInput.from_pretrained(pretrained.dist_in)

    def identity(self):
        return dict(super().identity(), m1_sha256=self.front_sha, m2_init_sha256=self.init_sha, data=self.data)

    def forward(self, batch):
        indices = pair_index(batch, only_valid=False)
        with torch.no_grad():
            _, pair = self.front(batch)
            probs = self.front.logits(pair, *indices).log_softmax(-1).exp()
        return self.model(batch, delta=self.model.dist_in(probs, batch.execution_layout["mask"], indices))

    def loss(self, batch, rows, step):
        self.front.train()
        gap, pair = self.forward(batch)
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = ((gap.float() - (batch.y - mean) / std).abs() * valid).sum() / valid.sum().clamp_min(1)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        lam = getattr(self, "current_lambda", self.cfg["lambda_denoise"])
        return gap_l1 + lam * denoise, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())

    @torch.no_grad()
    def predictions(self, draws):
        """Dev Gap (draws, rows) in eV from pure 2D inputs; draws > 1 samples the front's dropout."""
        torch.manual_seed(0)
        self.front.train(draws > 1)
        self.model.eval()
        raw = np.empty((draws, len(self.truth)), dtype=np.float32)
        for cpu, rows in self.dev:
            # model fields only: no DFT coordinate or validity flag reaches a dev prediction
            batch = copy(development_cpu_view(cpu)).to(self.device, *MODEL_FIELDS, non_blocking=True)
            for draw in range(draws):
                gap, _ = self.forward(batch)
                raw[draw, rows] = (gap.float() * self.norm[1] + self.norm[0]).cpu().numpy()
        return raw

    def mae_mev(self, prediction):
        return float(np.abs(prediction - self.truth).mean() * 1000)

    def check_frozen(self):
        if weight_hash(self.front) != self.front_sha:
            raise RuntimeError("Frozen front weights changed")
        return True

    def evaluate(self):
        return dict(dev_k1_mae_meV=self.mae_mev(self.predictions(1)[0]), frozen_m1_unchanged=self.check_frozen())

    def finalize(self, engine):
        """Write dev_predictions.npz and gate3_cloud.json, under the names the stored scorers use."""
        self.model.load_state_dict(engine.ema.state_dict(), strict=True)
        one, eight = self.predictions(1), self.predictions(8).astype(np.float64)
        mean, median = eight.mean(0), np.median(eight, axis=0)
        record = dict(engine.identity, inference_dev_rows=len(self.truth), mae_k1_single_meV=self.mae_mev(one[0]),
                      mae_k8_m1_dropout_mean_meV=self.mae_mev(mean), mae_k8_m1_dropout_median_meV=self.mae_mev(median),
                      frozen_m1_unchanged=self.check_frozen(), m1_weight_sha256=self.front_sha,
                      m3_weight_sha256=weight_hash(self.model),
                      m3_checkpoint_sha256=sha256_file(engine.out / "final_ema.pt"))
        temp = engine.out / ".dev_predictions.tmp.npz"
        np.savez_compressed(temp, source_idx=np.arange(DEV_START, DEV_START + len(self.truth)), truth_eV=self.truth,
                            k1_single=one[0], k8_m1_dropout_mean=mean, k8_m1_dropout_median=median,
                            k1_draws_eV=one, k8_m1_dropout_draws_eV=eight,
                            metadata_json=json.dumps(record))
        temp.replace(engine.out / "dev_predictions.npz")
        atomic_json_write(record, engine.out / "gate3_cloud.json")
        print("GATE3_CLOUD " + json.dumps(record), flush=True)


TASKS = {task.stage: task for task in (PretrainTask, FrontTask, BackTask)}
