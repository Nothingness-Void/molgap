"""Common resumable family session; admission and artifact publication stay external.

Trusted owning adapters bind the event callbacks after source, role, runtime and
resource admission. This is not a CLI, release certificate or RML validator.
"""
from __future__ import annotations

from copy import deepcopy
import math

from ..family_training_core import LoopProgress, run_training_loop
from ..family_training_kernel import ContractSchedule, FamilyKernel
from ..family_training_loaders import FamilyLoaders
from ..common.spec import require


def _validate_rng_state(state):
    import torch
    require(isinstance(state, dict) and {"python", "numpy", "torch", "cuda"} <= set(state), "Incomplete Python/NumPy/Torch/CUDA RNG resume state")
    for value in (state["torch"], *state["cuda"]):
        require(isinstance(value, torch.Tensor) and value.dtype == torch.uint8 and (value.ndim == 1) and len(value), "Invalid torch/CUDA RNG state")
    python = state["python"]
    numpy = state["numpy"]
    require(isinstance(python, tuple) and len(python) == 3 and isinstance(python[1], tuple), "Invalid Python RNG state")
    require(isinstance(numpy, tuple) and len(numpy) == 5 and isinstance(numpy[1], list) and numpy[1] and not any(type(n) is not int or not 0 <= n < 2**32 for n in numpy[1]), "Invalid tensor-safe NumPy RNG state")


def tensor_safe_rng_state(state: dict) -> dict:
    """Translate the existing RNG helper's NumPy array to safe primitive data."""
    import copy
    result = copy.deepcopy(state)
    numpy_state = result.get("numpy")
    if isinstance(numpy_state, tuple) and len(numpy_state) == 5 and hasattr(numpy_state[1], "tolist"):
        result["numpy"] = (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])
    _validate_rng_state(result)
    return result


def _finite_tree(value, label):
    import torch
    from ..training_reproducibility import nonfinite_tensor_keys

    tensors, paths, host_failure = {}, [], []

    def visit(child, path):
        if host_failure:
            return
        if isinstance(child, torch.Tensor):
            # Ordinals keep distinct tensors even when their display paths collide.
            tensors[len(paths)] = child
            paths.append(path)
        elif isinstance(child, dict):
            for key, item in child.items():
                visit(item, path + "." + str(key))
        elif isinstance(child, (list, tuple)):
            for item in child:
                visit(item, path)
        elif isinstance(child, float) and not math.isfinite(child):
            host_failure.append(path)

    visit(value, label)
    failures = nonfinite_tensor_keys(tensors)
    if failures or host_failure:
        path = paths[failures[0]] if failures else host_failure[0]
        raise ValueError("Nonfinite checkpoint state: " + path)


def validate_optimizer_schedule(recipe, optimizer, scheduler, *, step, pass_index, offset):
    """Validate frozen update semantics without constructing a model or optimizer."""
    import torch
    from ..family_training_recipe import ADAMW_BETAS, ADAMW_EPSILON
    groups = optimizer.get("param_groups")
    expected_decays = (recipe.weight_decay, 0.0) if recipe.no_decay_modules else (recipe.weight_decay,)
    if recipe.optimizer != "adamw":
        expected_decays = (recipe.weight_decay, recipe.weight_decay)
    if not isinstance(groups, list) or len(groups) != len(expected_decays) or any(type(g) is not dict for g in groups):
        raise ValueError("Optimizer parameter-group count differs from recipe")
    ids = []
    muon_ids = set()
    soap_ids = set()
    for index, (g, wd) in enumerate(zip(groups, expected_decays)):
        soap = recipe.optimizer == "k1-soap-adamw-fp32-v1" and index == 0
        hidden_algorithm = "soap" if recipe.optimizer == "k1-soap-adamw-fp32-v1" else "muon"
        if recipe.optimizer != "adamw" and g.get("algorithm") != (hidden_algorithm, "adamw")[index]:
            raise ValueError("Resume changed frozen optimizer partition")
        frozen = {"betas": ADAMW_BETAS, "eps": ADAMW_EPSILON, "weight_decay": wd,
            "amsgrad": False, "maximize": False, "capturable": False, "differentiable": False,
            "foreach": None if recipe.family == "neural_atom_k1" else True,
            "fused": None if recipe.family == "neural_atom_k1" else False}
        if soap:
            raise RuntimeError("K1 SOAP optimizer archived at git tag pre-infra-slim-20261209")
        for name, value in frozen.items():
            if name not in g or type(g[name]) is not type(value) or g[name] != value:
                raise ValueError("Resume changed frozen AdamW field: " + name)
        require(not ('decoupled_weight_decay' in g and g['decoupled_weight_decay'] is not True), "Resume changed AdamW decoupled weight decay")
        g_ids = g.get("params")
        if not isinstance(g_ids, list) or not g_ids or any(type(v) is not int for v in g_ids) or g_ids != list(range(len(ids), len(ids) + len(g_ids))):
            raise ValueError("Resume parameter mapping differs from frozen group ordering")
        ids.extend(g_ids)
        if recipe.optimizer != "adamw" and index == 0:
            (soap_ids if soap else muon_ids).update(g_ids)
    group = groups[0]
    require(not any((g.get('lr') != group.get('lr') for g in groups[1:])), "Resume parameter groups diverge in learning rate")
    moments = optimizer.get("state")
    require(not (not isinstance(moments, dict) or not moments or (not set(moments) <= set(ids))), "Missing or unbound optimizer moments")
    for parameter_id, record in moments.items():
        keys = ("momentum_buffer",) if parameter_id in muon_ids else ("exp_avg", "exp_avg_sq")
        required = {"step", *keys}
        if parameter_id in soap_ids:
            required.update(("GG", "Q", "precondition_frequency", "shampoo_beta"))
        require(not (type(record) is not dict or set(record) != required), "Incomplete optimizer moments")
        count = record["step"]
        if parameter_id in soap_ids:
            require(not (type(count) is not int or not 0 <= count < step), "SOAP update exposure is outside acknowledged work")
        elif (not isinstance(count, torch.Tensor) or count.ndim != 0 or not count.is_floating_point() or
                not bool(torch.isfinite(count)) or not 1 <= float(count) <= step or float(count) != int(float(count))):
            raise ValueError("Optimizer update exposure is outside acknowledged work")
        first, second = record[keys[0]], record[keys[-1]]
        if (not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor) or
                not first.is_floating_point() or first.shape != second.shape or first.dtype != second.dtype):
            raise ValueError("Optimizer moment tensor schema differs")
        if parameter_id in soap_ids:
            require(not (first.ndim != 2 or first.dtype != torch.float32), "SOAP moments require FP32 hidden matrices")
            for name in ("precondition_frequency", "shampoo_beta"):
                if type(record[name]) is not type(SOAP_POLICY[name]) or record[name] != SOAP_POLICY[name]:
                    raise ValueError("Resume changed frozen SOAP state: " + name)
            for name in ("GG", "Q"):
                matrices = record[name]
                require(not (type(matrices) is not list or len(matrices) != first.ndim), "SOAP preconditioner dimensions differ")
                for size, matrix in zip(first.shape, matrices):
                    if size > SOAP_POLICY["max_precond_dim"]:
                        require(not (type(matrix) is not list or matrix), "SOAP excluded preconditioner dimension changed")
                    elif (not isinstance(matrix, torch.Tensor) or matrix.shape != (size, size)
                            or matrix.dtype != torch.float32):
                        raise ValueError("SOAP preconditioner tensor schema differs")
    schedule = recipe.schedule
    units = pass_index if schedule.epoch_based else step
    if (type(scheduler) is not dict or set(scheduler) != {"completed_units", "native"}
            or type(scheduler["completed_units"]) is not int or scheduler["completed_units"] != units):
        raise ValueError("Scheduler exposure differs from the frozen update axis")
    if schedule.kind.startswith("cosine_"):
        native = scheduler["native"]
        if (type(native) is not dict or type(native.get("T_max")) is not int or native.get("T_max") != schedule.total_units or
                native.get("eta_min") != schedule.minimum_lr or native.get("base_lrs") != [recipe.learning_rate] * len(groups) or
                type(native.get("last_epoch")) is not int or native.get("last_epoch") != units or
                type(native.get("_step_count")) is not int or native.get("_step_count") != units + 1 or
                native.get("_last_lr") != [g.get("lr") for g in groups] or any(g.get("initial_lr") != recipe.learning_rate for g in groups)):
            raise ValueError("Resume changed frozen native cosine schedule")
        expected_lr = schedule.minimum_lr + (recipe.learning_rate - schedule.minimum_lr) * .5 * (
            1 + math.cos(math.pi * units / schedule.total_units))
    else:
        require(scheduler['native'] is None, "Warmup schedule cannot restore a native cosine scheduler")
        epoch = pass_index if offset else pass_index - 1
        expected_lr = schedule.pre_update_lr(epoch if schedule.epoch_based else step, recipe.learning_rate)
    lr = group.get("lr")
    # Native cosine uses an iterative recurrence, not its closed-form expression.
    # This check permits double-precision roundoff only; it never rewrites LR.
    if type(lr) not in (float, int) or not math.isfinite(lr) or not math.isclose(
            lr, expected_lr, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError("Resume learning rate differs from the frozen trajectory")


def validate_session_resume(recipe, state):
    """One metadata/finite-state check shared by replay loading and CPU inspection."""
    import torch
    from ..family_training_recipe import ema_label
    required = {"model", "optimizer", "scheduler", "ema", "rng_state", "cursor",
                "optimizer_step", "sample_presentations", *(("auxiliary_ema",) if recipe.auxiliary_ema_decays else ())}
    require(not (type(state) is not dict or set(state) != required), "Incomplete family resume state")
    cursor, plan, step = state["cursor"], recipe.loop_plan, state["optimizer_step"]
    keys = {"recipe_identity", "pass_index", "next_batch", "status", "pending_absolute",
            "pending_rows", "best_development_mae_eV", "selected_step", "optimizer_state_ids"}
    if recipe.auxiliary_ema_decays:
        keys.add("auxiliary_selections")
    if recipe.clean_bn is not None:
        keys.add("weight_state")
    if type(cursor) is dict and "norm_diagnostics" in cursor:
        keys.add("norm_diagnostics")
    if (type(cursor) is not dict or set(cursor) != keys or cursor["recipe_identity"] != recipe.identity
            or type(step) is not int or not 1 <= step <= plan.optimizer_steps):
        raise ValueError("Resume identity or step differs from the frozen recipe")
    if "norm_diagnostics" in cursor:
        diagnostic = cursor["norm_diagnostics"]
        if (type(diagnostic) is not dict
                or diagnostic.get("format") != "molgap-k1-norm-diagnostics-v1"
                or diagnostic.get("completed_updates") != step):
            raise ValueError("Normalization diagnostic history differs from resume step")
    pass_index, offset = divmod(step, plan.steps_per_pass)
    rows_per_pass = plan.steps_per_pass * plan.physical_batch_size if plan.drop_last else plan.train_rows
    pending_rows = min(offset * plan.physical_batch_size, rows_per_pass)
    if (type(cursor["pass_index"]) is not int or type(cursor["next_batch"]) is not int or
            (cursor["pass_index"], cursor["next_batch"]) != (pass_index, offset) or
            type(state["sample_presentations"]) is not int or
            state["sample_presentations"] != pass_index * rows_per_pass + pending_rows or
            type(cursor["pending_rows"]) is not int or cursor["pending_rows"] != pending_rows or
            cursor["status"] not in {"running", "paused", "complete"} or
            (cursor["status"] == "complete") != (step == plan.optimizer_steps)):
        raise ValueError("Resume cursor/exposure differs from acknowledged work")
    values = cursor["pending_absolute"]
    if (type(values) is not list or len(values) != offset or any(
            not isinstance(value, torch.Tensor) or value.ndim != 0 or not value.is_floating_point()
            or not bool(torch.isfinite(value)) or bool(value < 0) for value in values)):
        raise ValueError("Resume partial-pass metrics are incomplete")
    require(not (values and any((value.dtype != values[0].dtype for value in values))), "Resume partial-pass metric dtype changed")
    best, selected = cursor["best_development_mae_eV"], cursor["selected_step"]
    require(not (best is not None and (type(best) not in (float, int) or not math.isfinite(best) or best < 0)), "Invalid retained development metric")
    require(not (selected is not None and (type(selected) is not int or not 1 <= selected <= step)), "Invalid selected optimizer step")
    if recipe.dataset.development:
        if (best is None) != (selected is None) or ((pass_index > 0) != (best is not None)):
            raise ValueError("Resume has missing development selection history")
        require(not (selected is not None and selected % plan.steps_per_pass), "Development selection did not occur at a complete pass")
    elif best is not None or selected != (step if step == plan.optimizer_steps else None):
        raise ValueError("Final-only recipe contains development selection")
    if recipe.auxiliary_ema_decays:
        aux_sel = cursor["auxiliary_selections"]
        expected_labels = [ema_label(d) for d in recipe.auxiliary_ema_decays]
        require(not (type(aux_sel) is not dict or list(aux_sel) != expected_labels), "Resume auxiliary EMA selection keys differ from recipe")
        for entry in aux_sel.values():
            if type(entry) is not dict or set(entry) != {"best_development_mae_eV", "selected_step"}:
                raise ValueError("Invalid auxiliary EMA selection entry")
            ab, astep = entry["best_development_mae_eV"], entry["selected_step"]
            if ab is not None and (type(ab) not in (float, int) or not math.isfinite(ab) or ab < 0):
                raise ValueError("Invalid auxiliary EMA development metric")
            require(not (astep is not None and (type(astep) is not int or not 1 <= astep <= step)), "Invalid auxiliary EMA selected step")
            if recipe.dataset.development:
                if (ab is None) != (astep is None) or ((pass_index > 0) != (ab is not None)) or (astep is not None and astep % plan.steps_per_pass):
                    raise ValueError("Resume auxiliary EMA selection history is incomplete")
            elif ab is not None or astep != (step if step == plan.optimizer_steps else None):
                raise ValueError("Final-only recipe contains auxiliary development selection")
    units = pass_index if recipe.schedule.epoch_based else step
    if type(state["scheduler"]) is not dict or state["scheduler"].get("completed_units") != units:
        raise ValueError("Resume schedule cursor differs from optimizer exposure")
    require((state['ema'] is None) == (recipe.ema_decay is None), "Resume EMA policy changed")
    for name in ("model", "optimizer", "scheduler"):
        if not isinstance(state[name], dict) or not state[name]:
            raise ValueError("Incomplete family resume " + name)
    optimizer = state["optimizer"]
    require(not (not isinstance(optimizer.get('state'), dict) or not optimizer.get('param_groups')), "Incomplete optimizer resume state")
    validate_optimizer_schedule(recipe, optimizer, state["scheduler"], step=step, pass_index=pass_index, offset=offset)
    initialized = cursor["optimizer_state_ids"]
    if (type(initialized) is not list or any(type(index) is not int for index in initialized)
            or any(type(index) is not int for index in optimizer["state"])
            or initialized != sorted(optimizer["state"])):
        raise ValueError("Resume lost acknowledged optimizer moments")
    # SSMA can legitimately skip its conditional residual on an edgeless batch.
    # Other registered modes update every parameter; do not permit lazy reset.
    all_group_ids = [idx for g in optimizer["param_groups"] for idx in g.get("params", [])]
    require(not (recipe.mode != 'ssma' and set(initialized) != set(all_group_ids)), "Resume is missing required optimizer moments")
    require(not any((not isinstance(value, torch.Tensor) for value in state['model'].values())), "Invalid resume model tensors")
    def _check_ema_dict(ema_dict, label):
        if (not isinstance(ema_dict, dict) or ema_dict.keys() != state["model"].keys() or any(
                not isinstance(v, torch.Tensor) or v.shape != state["model"][k].shape or v.dtype != state["model"][k].dtype
                for k, v in ema_dict.items())):
            raise ValueError(label + " tensor schema differs from model")
    if state["ema"] is not None:
        _check_ema_dict(state["ema"], "Resume EMA")
    if recipe.auxiliary_ema_decays:
        aux_state = state["auxiliary_ema"]
        if type(aux_state) is not dict or list(aux_state) != [ema_label(d) for d in recipe.auxiliary_ema_decays]:
            raise ValueError("Resume auxiliary EMA keys differ from recipe")
        for k, v in aux_state.items():
            _check_ema_dict(v, "Resume auxiliary EMA " + k)
    _finite_tree(state, "family.resume")
    _validate_rng_state(state["rng_state"])
    if recipe.clean_bn is not None:
        from ..family_training_state import validate_training_state
        component = cursor["weight_state"]
        if (type(component) is not dict or set(component) != {"format", "raw_revision", "clean"}
                or component["raw_revision"] != step):
            raise ValueError("Calibration revision differs from EMA update exposure")
        validate_training_state({**component, "live": dict(state["model"]), "raw_ema": state["ema"]},
            state["model"], raw_available=True, calibration_policy=recipe.clean_bn, allow_missing_clean=True)
        if step == plan.optimizer_steps and (component["clean"] is None or component["clean"]["stale"]):
            raise ValueError("Clean endpoint lacks fresh calibrated state")
    return LoopProgress(step, state["sample_presentations"], pass_index, offset, cursor["status"])


class FamilyTrainingSession:
    """One algorithm at all scales; scale-specific contracts select explicit policies."""
    def __init__(self, kernel: FamilyKernel, loaders: FamilyLoaders, *, checkpoint,
                 selected, pass_finished, batch_finished=None, checkpoint_builder=None):
        if not isinstance(kernel, FamilyKernel) or not isinstance(loaders, FamilyLoaders):
            raise TypeError("Expected family kernel and persistent input pool")
        require(kernel.recipe.identity == loaders.recipe.identity, "Kernel/input recipe mismatch")
        if not all(callable(hook) for hook in (checkpoint, selected, pass_finished)):
            raise TypeError("Atomic checkpoint, selection and reporting owners are required")
        self.kernel, self.loaders, self.recipe = kernel, loaders, kernel.recipe
        self.schedule = ContractSchedule(kernel)
        self.checkpoint, self.selected, self.pass_finished = checkpoint, selected, pass_finished
        if batch_finished is not None and not callable(batch_finished):
            raise TypeError("Batch reporting must be callable")
        if checkpoint_builder is not None and not callable(checkpoint_builder):
            raise TypeError("Checkpoint builder sink must be a trusted callable")
        self.batch_finished, self.checkpoint_builder = batch_finished, checkpoint_builder
        self.progress = LoopProgress(0, 0, 0, 0, "running")
        self.pending_absolute, self.pending_rows = [], 0
        self._metric_host, self._metric_dtype = [], None
        self.best, self.selected_step = None, None
        from ..family_training_recipe import ema_label
        self.auxiliary_best = {ema_label(d): None for d in self.recipe.auxiliary_ema_decays}
        self.auxiliary_selected_step = {ema_label(d): None for d in self.recipe.auxiliary_ema_decays}
        self._last_update_learning_rates = None
        self.closed = False

    def _flush_metrics(self):
        import torch
        if self.pending_absolute:
            first = self.pending_absolute[0]
            if any(value.ndim != 0 or value.dtype != first.dtype or value.device != first.device
                    or not value.is_floating_point() for value in self.pending_absolute):
                raise ValueError("Expected matching floating-point batch metrics")
            require(not (self._metric_dtype is not None and self._metric_dtype != first.dtype), "Partial-pass metric dtype changed")
            self._metric_dtype = first.dtype
            # Only new scalars cross to CPU. Python floats preserve each FP32/64
            # value exactly; reporting still adds them in original batch order.
            self._metric_host.extend(torch.stack(self.pending_absolute).detach().cpu().tolist())
            self.pending_absolute = []

    def _cursor(self, optimizer_state):
        import torch
        self._flush_metrics()
        values = list(torch.tensor(self._metric_host, dtype=self._metric_dtype).unbind()) if self._metric_host else []
        cursor = {"recipe_identity": self.recipe.identity, "pass_index": self.progress.pass_index,
            "next_batch": self.progress.next_batch, "status": self.progress.status,
            "pending_absolute": values, "pending_rows": self.pending_rows,
            "best_development_mae_eV": self.best, "selected_step": self.selected_step,
            "optimizer_state_ids": sorted(optimizer_state["state"])}
        if self.recipe.auxiliary_ema_decays:
            cursor["auxiliary_selections"] = {k: {"best_development_mae_eV": self.auxiliary_best[k],
                "selected_step": self.auxiliary_selected_step[k]} for k in self.auxiliary_best}
        if self.recipe.clean_bn is not None:
            cursor["weight_state"] = self.kernel.training_state.calibration_state_dict()
        return cursor

    def _checkpoint_state(self):
        from ..training_reproducibility import capture_rng_state
        optimizer_state = self.kernel.optimizer.state_dict()
        state = {"model": self.kernel.model.state_dict(), "optimizer": optimizer_state,
            "scheduler": self.schedule.state_dict(),
            "ema": self.kernel.ema.state_dict() if self.kernel.ema is not None else None,
            "rng_state": tensor_safe_rng_state(capture_rng_state()), "cursor": self._cursor(optimizer_state),
            "optimizer_step": self.progress.optimizer_step,
            "sample_presentations": self.progress.sample_presentations}
        if self.kernel.auxiliary_emas:
            state["auxiliary_ema"] = {k: aux.state_dict() for k, aux in self.kernel.auxiliary_emas.items()}
        return state

    def state_dict(self):
        state = self._checkpoint_state()
        _finite_tree(state, "family.checkpoint")
        return state

    def load_state_dict(self, state):
        """Restore same-recipe work, never resume a different budget or data identity."""
        import torch
        from ..training_reproducibility import restore_rng_state
        require(not (self.closed or self.progress.optimizer_step), "Resume requires a fresh session")
        progress = validate_session_resume(self.recipe, state)
        cursor = state["cursor"]
        current = self.kernel.model.state_dict()
        if (not isinstance(state["model"], dict) or current.keys() != state["model"].keys() or any(
                not isinstance(state["model"][key], torch.Tensor) or
                value.shape != state["model"][key].shape or value.dtype != state["model"][key].dtype
                for key, value in current.items())):
            raise ValueError("Resume model tensor schema changed")
        expected_groups = self.kernel.optimizer.state_dict()["param_groups"]
        observed_groups = state["optimizer"]["param_groups"]
        for expected, observed in zip(expected_groups, observed_groups):
            keys = set(expected) - {"lr", "initial_lr"}
            require(not any((observed.get(key) != expected[key] for key in keys)), "Resume optimizer defaults or parameter ordering changed")
        names = {id(value): name for name, value in self.kernel.model.named_parameters()}
        for parameter_id, parameter in enumerate(p for g in self.kernel.optimizer.param_groups for p in g["params"]):
            moments = state["optimizer"]["state"].get(parameter_id)
            if (moments is None and parameter.requires_grad and
                    not (self.recipe.mode == "ssma" and names[id(parameter)].startswith("k1_joint_aggregation."))):
                raise ValueError("Resume lost required parameter moments")
            if moments is not None:
                moment_keys = (("exp_avg", "exp_avg_sq") if self.recipe.optimizer == "k1-soap-adamw-fp32-v1"
                    else tuple(key for key in moments if key != "step"))
                if any(moments[key].shape != parameter.shape or moments[key].dtype != parameter.dtype
                        for key in moment_keys):
                    raise ValueError("Resume optimizer moments do not match the live parameter schema")
        _finite_tree(state, "family.resume")
        _validate_rng_state(state["rng_state"])
        previous = deepcopy(self.state_dict())
        def install(value):
            if self.recipe.clean_bn is not None:
                component = value["cursor"]["weight_state"]
                self.kernel.training_state.load_state_dict({**component, "live": dict(value["model"]),
                    "raw_ema": value["ema"]},
                    calibration_policy=self.recipe.clean_bn if component["clean"] is not None else None)
            else:
                self.kernel.model.load_state_dict(value["model"], strict=True)
            self.kernel.optimizer.load_state_dict(value["optimizer"])
            self.schedule.load_state_dict(value["scheduler"])
            if self.kernel.ema is not None:
                self.kernel.ema.load_state_dict(value["ema"])
            for k, aux in self.kernel.auxiliary_emas.items():
                aux.load_state_dict(value["auxiliary_ema"][k])
            restore_rng_state(value["rng_state"])
        try:
            install(state)
        except Exception:
            install(previous)
            raise
        self.pending_absolute = []
        values = cursor["pending_absolute"]
        self._metric_host = torch.stack(values).detach().cpu().tolist() if values else []
        self._metric_dtype = values[0].dtype if values else None
        self.pending_rows = cursor["pending_rows"]
        self.best, self.selected_step = cursor["best_development_mae_eV"], cursor["selected_step"]
        for k in self.auxiliary_best:
            self.auxiliary_best[k] = cursor["auxiliary_selections"][k]["best_development_mae_eV"]
            self.auxiliary_selected_step[k] = cursor["auxiliary_selections"][k]["selected_step"]
        self.progress = progress

    def _select(self, progress, evaluation=None):
        weights = self.recipe.selection_weights
        if weights == "clean-ema":
            self.kernel.calibrate(self.loaders)
        self.kernel.training_state.evaluate("raw-ema" if weights == "ema" else weights,
            lambda model: self.selected(progress, weights, model.state_dict(), evaluation),
            calibration_policy=self.recipe.clean_bn if weights == "clean-ema" else None)
        self.selected_step = progress.optimizer_step
        for k in self.auxiliary_selected_step:
            self.kernel.training_state.evaluate("ema-" + k,
                lambda model, key=k: self.selected(progress, "ema-" + key, model.state_dict(), None))
            self.auxiliary_selected_step[k] = progress.optimizer_step

    def _finish_pass(self, pass_index, progress):
        from ..training_reproducibility import sum_scalar_metrics
        self.progress = progress
        self.schedule.after_pass(pass_index, progress)
        self._flush_metrics()
        metric = sum_scalar_metrics(self._metric_host) / self.pending_rows
        self.pending_absolute, self.pending_rows = [], 0
        self._metric_host, self._metric_dtype = [], None
        evaluation = None
        live_evaluation = None
        ema_evaluation = None
        if self.recipe.dataset.development:
            if self.recipe.selection_weights == "clean-ema":
                self.kernel.calibrate(self.loaders)
            observed = []
            def select_evaluation(result):
                if observed:
                    raise RuntimeError("Evaluation observer requires one active weight view")
                observed.append(result)
                if self.best is None or result["mae_eV"] < self.best:
                    weights = self.recipe.selection_weights
                    self.selected(progress, weights, self.kernel.evaluation_model.state_dict(), result)
                    self.selected_step = progress.optimizer_step
                    self.best = result["mae_eV"]
            evaluation = self.kernel.evaluate(self.loaders, on_evaluation=select_evaluation)
            if len(observed) != 1 or observed[0] is not evaluation:
                raise RuntimeError("Evaluation adapter did not retain its observed result")
            from ..family_training_policy import mode_policy
            policy = mode_policy(self.recipe.family, self.recipe.mode)
            for weights in dict.fromkeys((*policy.extra_development_weights, *self.recipe.development_reports)):
                if weights != self.recipe.selection_weights:
                    if weights == "live":
                        live_evaluation = self.kernel.evaluate(self.loaders, weights=weights)
                    elif weights == "ema":
                        ema_evaluation = self.kernel.evaluate(self.loaders, weights=weights)
            aux_evaluations = {}
            for k in self.auxiliary_best:
                def select_aux(result, key=k):
                    if self.auxiliary_best[key] is None or result["mae_eV"] < self.auxiliary_best[key]:
                        self.selected(progress, "ema-" + key, self.kernel.evaluation_model.state_dict(), result)
                        self.auxiliary_selected_step[key] = progress.optimizer_step
                        self.auxiliary_best[key] = result["mae_eV"]
                aux_evaluations[k] = self.kernel.evaluate(self.loaders, weights="ema-" + k, on_evaluation=select_aux)
        else:
            aux_evaluations = {}
        metrics = {"normalized_train_gap_mae": metric, "development": evaluation}
        metrics["learning_rates_used"] = self._last_update_learning_rates
        metrics["scheduler_next_learning_rates"] = [group["lr"] for group in self.kernel.optimizer.param_groups]
        if live_evaluation is not None:
            metrics["development_live"] = live_evaluation
        if ema_evaluation is not None:
            metrics["development_ema"] = ema_evaluation
        if aux_evaluations:
            metrics["development_auxiliary_ema"] = aux_evaluations
        self.pass_finished(progress, metrics)

    def _persist(self, progress):
        from ..training_reproducibility import finite_validation_scope
        self.progress = progress
        try:
            with finite_validation_scope():
                if progress.status == "complete" and not self.recipe.dataset.development:
                    self._select(progress)
                if self.checkpoint_builder is None:
                    self.checkpoint(progress, self.state_dict())
                else:
                    # Registered publication validates the full snapshot once;
                    # generic callbacks still receive independently checked state.
                    self.checkpoint_builder(progress, self._checkpoint_state)
        except Exception:
            self.progress = LoopProgress(progress.optimizer_step, progress.sample_presentations,
                progress.pass_index, progress.next_batch, "persistence_failed")
            raise

    def run(self, *, should_pause=None):
        if self.closed:
            raise RuntimeError("Family session is closed")
        def step(batch, *, check_finite):
            # before_step has applied warmup; after_step/after_pass may change LR.
            self._last_update_learning_rates = [group["lr"] for group in self.kernel.optimizer.param_groups]
            return self.kernel.step(batch, check_finite=check_finite)
        def observe(processed):
            _, absolute, rows = processed.value
            if rows != processed.rows:
                raise RuntimeError("Family kernel metric exposure differs from batch rows")
            self.pending_absolute.append(absolute)
            self.pending_rows += rows
        def report(progress):
            self.batch_finished(progress, learning_rates=[group["lr"] for group in self.kernel.optimizer.param_groups])
        try:
            if self.recipe.dataset.development:
                from inspect import Parameter, signature
                parameters = signature(self.kernel.evaluate).parameters
                observer = parameters.get("on_evaluation")
                if not (observer is not None and observer.kind in {
                        Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}) and not any(
                        item.kind == Parameter.VAR_KEYWORD for item in parameters.values()):
                    raise TypeError("Evaluation adapter must accept the on_evaluation keyword")
            return run_training_loop(self.kernel.model, self.recipe.loop_plan, self.loaders.train,
                step, self._persist, start_step=self.progress.optimizer_step,
                before_pass=self.schedule.before_pass, before_step=self.schedule.before_step,
                after_step=self.schedule.after_step, after_pass=self._finish_pass,
                observe_batch=observe, should_pause=should_pause,
                report_progress=report if self.batch_finished is not None else None)
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.loaders.close()
            finally:
                self.kernel.close()


# Retained pickles continue to name the historical owner.
for _compat_object in (validate_optimizer_schedule, validate_session_resume, FamilyTrainingSession,):
    _compat_object.__module__ = "molgap.family_training_session"
del _compat_object
