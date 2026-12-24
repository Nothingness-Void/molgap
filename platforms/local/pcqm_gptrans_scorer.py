"""Scorer for gptrans_t checkpoints: the default --scorer of pcqm_tail_holdout_eval.py and pcqm_official_valid_eval.py.

A scorer file defines scorer(recipe_path, initial_state, weights_key) -> (load, predict, recipe), with
load(checkpoint, device) -> model and predict(model, graphs, mean_eV, std_eV, device) -> one eV prediction per graph.
recipe identifies what was built; its target_mean_eV / target_std_eV, if any, are checked. predict gets no labels.
"""
from pathlib import Path

import torch


def gptrans_scorer(recipe_path, initial_state, key):
    """The frozen recipe rebuilds the model (addons included), a checkpoint supplies its weights."""
    assert recipe_path and initial_state, "the gptrans_t scorer needs --recipe and --initial-state"
    from copy import copy
    from torch_geometric.loader import DataLoader
    from molgap.family_training_kernel import load_family_model, mode_policy
    from molgap.family_training_runner import read_recipe
    from molgap.gptrans_execution_backend import prepare_layout, prepared_forward
    from molgap.gptrans_execution_hotpath import MODEL_FIELDS
    _, recipe = read_recipe(recipe_path)
    policy = mode_policy(recipe.family, recipe.mode)
    prepare = policy.prepare_batch

    def load(path, device):
        model, _ = load_family_model(recipe, Path(initial_state))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)[key], strict=True)
        return model.to(device).eval()

    def predict(model, graphs, mean, std, device, batch_size=1024):
        out = []
        with torch.no_grad():
            for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
                batch = prepare_layout(copy(batch))
                if prepare is not None:
                    batch = prepare(batch, training=False)
                extra = tuple(f for f in policy.extra_batch_fields if hasattr(batch, f))
                out.append(prepared_forward(model, batch.to(device, *MODEL_FIELDS, *extra)).double().cpu())
        return torch.cat(out) * std + mean
    return load, predict, recipe


scorer = gptrans_scorer
