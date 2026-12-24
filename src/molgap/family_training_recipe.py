"""Typed execution recipes for the shared K1/GPTrans trainer.

This is an executable configuration, not a replacement V5/RML schema or a
resource/role release. Platform names and mount paths do not select algorithms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path

from .family_training_core import LoopPlan
from .family_training_data import DatasetSelection, _json
from .common.wire import canonical_fingerprint
from .family_training_state import CalibrationPolicy
from .common.spec import ScheduleSpec, _digest, _text, require, _recipe_integer as _integer, _recipe_number as _number  # noqa: F401


RECIPE_FORMAT = "molgap-family-training-recipe-v1"
ADAMW_BETAS = (.9, .999)
ADAMW_EPSILON = 1e-8
from .experiment_spec import ema_label, shared_training_adapters
from .experiment_catalog import FAMILIES
from .family_training_policy import mode_policy

# Reviewed normalization owners. Recipes name the kind; classes stay in code.
NORM_MODULE_TYPES = {"LayerNorm": "LayerNorm", "BatchNorm": "_BatchNorm"}


def optimizer_identity(record):
    return canonical_fingerprint({"recipe": {k: record[k] for k in (
        "learning_rate", "weight_decay", "gradient_clip", "no_decay_modules", "optimizer") if k in record},
        "policy": {k: record["execution_policy"][k] for k in (
            "adamw_betas", "adamw_epsilon", "muon", "soap") if k in record["execution_policy"]}})


MODES = {family: tuple(dict.fromkeys(("reference", *(entry.mode for entry in adapter.addons))))
    for family, adapter in shared_training_adapters().items()}
# Runtime flags from each shared family's contract file.
EXECUTION = {family: FAMILIES[adapter.family].execution for family, adapter in shared_training_adapters().items()}


@dataclass(frozen=True)
class FamilyRecipe:
    family: str
    mode: str
    seed: int
    initialization_sha256: str
    dataset: DatasetSelection
    train_rows: int
    development_rows: int
    optimizer_steps: int
    learning_rate: float
    weight_decay: float
    schedule: ScheduleSpec
    selection: str
    sampler: str
    checkpoint_every: int
    target_mean_eV: float
    target_std_eV: float
    ema_decay: float | None = None
    batch_size: int = 128
    gradient_clip: float = 1.0
    finite_check_every: int = 50
    drop_last: bool = True
    torch_version: str = "2.11.0"
    input_sidecar: DatasetSelection | None = None
    k1_execution: dict | None = None  # sealed K1 only; archived at pre-infra-slim-20261209
    addons: tuple[dict, ...] = ()
    clean_bn: CalibrationPolicy | None = None
    resume_chunks: bool = False
    development_reports: tuple[str, ...] = ()
    no_decay_modules: tuple[str, ...] = ()
    auxiliary_ema_decays: tuple[float, ...] = ()
    optimizer: str = "adamw"

    def __post_init__(self):
        if self.family not in MODES or self.mode not in MODES[self.family]:
            raise ValueError("Unknown executable family/addon mode")
        if self.optimizer != "adamw":
            raise ValueError("Unsupported optimizer; K1 Muon/SOAP archived at git tag pre-infra-slim-20261209")
        _text(self.mode, "mode")
        if type(self.resume_chunks) is not bool:
            raise ValueError("Resume chunk selection must be an exact boolean")
        if self.addons != ():
            raise ValueError("Slot-composed recipes run only from git tag strict-route-final")
        if self.k1_execution is not None:
            raise ValueError("K1 execution options archived at git tag pre-infra-slim-20261209")
        _integer(self.seed, "seed", 0)
        if self.seed > 2**32 - 1:
            raise ValueError("Seed exceeds the supported RNG range")
        _digest(self.initialization_sha256, "initialization_sha256")
        if type(self.dataset) is not DatasetSelection or type(self.schedule) is not ScheduleSpec:
            raise TypeError("Typed dataset and schedule are required")
        cycle = mode_policy(self.family, self.mode).input_sidecar_required
        if cycle is not None and cycle != (self.input_sidecar is not None):
            raise ValueError("Only the common-cycle mode requires a pinned input sidecar")
        if self.input_sidecar is not None and (type(self.input_sidecar) is not DatasetSelection or
                self.input_sidecar.development != self.dataset.development):
            raise ValueError("Sidecar roles differ from selected fixed-data roles")
        for key in ("train_rows", "optimizer_steps", "checkpoint_every", "finite_check_every", "batch_size"):
            _integer(getattr(self, key), key)
        _integer(self.development_rows, "development_rows", 0)
        batch = EXECUTION[self.family].batch_size
        if self.batch_size != batch:
            raise ValueError(f"Live family training retains physical batch {batch}")
        for key in ("learning_rate", "weight_decay", "gradient_clip"):
            _number(getattr(self, key), key)
        _number(self.target_mean_eV, "target_mean_eV")
        _number(self.target_std_eV, "target_std_eV")
        if self.target_std_eV <= 0:
            raise ValueError("Frozen train-only target standard deviation must be positive")
        if self.learning_rate <= 0 or self.gradient_clip <= 0 or self.schedule.minimum_lr > self.learning_rate:
            raise ValueError("Invalid learning-rate or gradient-clipping bounds")
        if self.selection not in {"best-development-live", "best-development-ema", "final-live", "final-ema",
                                  "best-development-clean-ema", "final-clean-ema"}:
            raise ValueError("Unsupported selection policy")
        if self.dataset.development != self.selection.startswith("best-development"):
            raise ValueError("Dataset role selection differs from the weight-selection policy")
        if self.dataset.development != (self.development_rows > 0):
            raise ValueError("Development row declaration differs from selected roles")
        if self.ema_decay is not None and (type(self.ema_decay) not in (float, int) or self.ema_decay not in (.999, .9999)):
            raise ValueError("Unsupported EMA decay")
        if self.selection.endswith("ema") and self.ema_decay is None:
            raise ValueError("EMA weight selection requires EMA state")
        if (type(self.development_reports) is not tuple or len(set(self.development_reports)) != len(self.development_reports)
                or any(v not in {"live", "ema"} for v in self.development_reports)
                or ("ema" in self.development_reports and self.ema_decay is None)):
            raise ValueError("Development reporting requires distinct available weight states")
        if (type(self.no_decay_modules) is not tuple or len(set(self.no_decay_modules)) != len(self.no_decay_modules)
                or any(name not in NORM_MODULE_TYPES for name in self.no_decay_modules)):
            raise ValueError("Zero-decay ownership must name distinct reviewed normalization module kinds")
        if (type(self.auxiliary_ema_decays) is not tuple or len(set(self.auxiliary_ema_decays)) != len(self.auxiliary_ema_decays)
                or any(type(v) not in (float, int) or v not in (.999, .9999) or v == self.ema_decay for v in self.auxiliary_ema_decays)
                or (self.auxiliary_ema_decays and (self.ema_decay is None or self.selection.endswith("clean-ema")
                    or (self.dataset.development and self.selection != "best-development-ema")))):
            raise ValueError("Auxiliary EMAs require distinct supported decays, a primary EMA and best-development-ema selection")
        if self.selection.endswith("clean-ema") and "ema" in self.development_reports:
            raise ValueError("Raw EMA reporting cannot overwrite the selected Clean-EMA trace field")
        if (self.clean_bn is not None) != self.selection.endswith("clean-ema"):
            raise ValueError("Clean selection requires an explicit calibration policy")
        if self.clean_bn is not None and (type(self.clean_bn) is not CalibrationPolicy or
                self.clean_bn.input_identity != self.dataset.manifest_sha256 or
                self.clean_bn.batch_size != self.batch_size or
                self.clean_bn.batches * self.batch_size > self.train_rows):
            raise ValueError("Calibration differs from selected training data/batch boundary")
        if self.sampler not in {"python-epoch-shuffle", "torch-pass-randperm"}:
            raise ValueError("Unsupported sampler policy")
        if type(self.drop_last) is not bool:
            raise ValueError("Tail policy must be an exact boolean")
        if self.torch_version not in {"2.7.1", "2.11.0"}:
            raise ValueError("Unsupported execution runtime pin")
        plan = self.loop_plan
        if self.dataset.development and self.optimizer_steps % plan.steps_per_pass:
            raise ValueError("Development selection requires a complete terminal pass")
        maximum_steps = self.schedule.total_units * (plan.steps_per_pass if self.schedule.epoch_based else 1)
        if self.optimizer_steps > maximum_steps:
            raise ValueError("Optimizer budget exceeds the frozen schedule")

    @property
    def selection_weights(self):
        return "clean-ema" if self.selection.endswith("clean-ema") else self.selection.rsplit("-", 1)[1]

    @property
    def loop_plan(self):
        return LoopPlan(self.train_rows, self.batch_size, self.optimizer_steps,
            self.checkpoint_every, self.finite_check_every,
            checkpoint_at_pass=self.dataset.development, drop_last=self.drop_last)

    @property
    def execution_policy(self):
        policy = {"name": "shared-family-accelerated", "family": self.family,
            "cpu_layout": True, "precision": "fp32", "tf32": False,
            "optimizer": "foreach-adamw",
            "adamw_betas": list(ADAMW_BETAS), "adamw_epsilon": ADAMW_EPSILON,
            "ema": "bound-foreach" if self.ema_decay is not None else None,
            "torch_version": self.torch_version}
        if self.k1_execution is not None:
            policy["k1_execution"] = dict(self.k1_execution)
        if self.no_decay_modules:
            policy["weight_decay_exempt"] = list(self.no_decay_modules)
        if self.auxiliary_ema_decays:
            policy["auxiliary_ema"] = [ema_label(v) for v in self.auxiliary_ema_decays]
        return policy

    def to_dict(self):
        values = asdict(self)
        if self.optimizer == "adamw": values.pop("optimizer")
        for name in ("input_sidecar", "k1_execution"):
            if getattr(self, name) is None: values.pop(name)
        if self.clean_bn is None: values.pop("clean_bn")
        else: values["clean_bn"] = self.clean_bn.to_dict()
        if not self.resume_chunks: values.pop("resume_chunks")
        for name in ("addons", "development_reports", "no_decay_modules", "auxiliary_ema_decays"):
            if not getattr(self, name): values.pop(name)
            else: values[name] = list(getattr(self, name))
        return {"format": RECIPE_FORMAT, **values, "execution_policy": self.execution_policy}

    @property
    def identity(self):
        return canonical_fingerprint(self.to_dict())

    @classmethod
    def from_dict(cls, record):
        expected = {field.name for field in fields(cls)} | {"format", "execution_policy"}
        for name in ("input_sidecar", "k1_execution", "addons", "clean_bn", "resume_chunks",
                     "development_reports", "no_decay_modules", "auxiliary_ema_decays", "optimizer"):
            if type(record) is dict and name not in record: expected.remove(name)
        if type(record) is not dict or set(record) != expected or record["format"] != RECIPE_FORMAT:
            raise ValueError("Missing or unknown shared training recipe fields")
        values = {field.name: record[field.name] for field in fields(cls) if field.name in record}
        if type(values["dataset"]) is not dict or type(values["schedule"]) is not dict:
            raise ValueError("Expected dataset/schedule objects")
        try:
            values["dataset"] = DatasetSelection(**values["dataset"])
            values["schedule"] = ScheduleSpec(**values["schedule"])
            if "development_reports" in values:
                if type(values["development_reports"]) is not list:
                    raise ValueError("Development reports must be a list")
                values["development_reports"] = tuple(values["development_reports"])
            for name in ("no_decay_modules", "auxiliary_ema_decays"):
                if name in values:
                    if type(values[name]) is not list:
                        raise ValueError("Optional recipe sequences must be lists")
                    values[name] = tuple(values[name])
            if "input_sidecar" in values:
                values["input_sidecar"] = DatasetSelection(**values["input_sidecar"])
            if "k1_execution" in values and type(values["k1_execution"]) is not dict:
                raise ValueError("Expected a K1 execution object")
            if "addons" in values:
                if type(values["addons"]) is not list:
                    raise ValueError("Ordered addons must be a list")
                values["addons"] = tuple(values["addons"])
            if "clean_bn" in values:
                values["clean_bn"] = CalibrationPolicy.from_dict(values["clean_bn"])
        except TypeError as exc:
            raise ValueError("Unknown dataset/schedule fields") from exc
        recipe = cls(**values)
        if canonical_fingerprint(record["execution_policy"]) != canonical_fingerprint(recipe.execution_policy):
            raise ValueError("Execution policy differs from the accelerated family default")
        return recipe


# A recipe file is the recipe plus its frozen acceptance and role bindings.
INTERFACES = {name: adapter.family for name, adapter in shared_training_adapters().items()}
METADATA = {"acceptance_requirements", "train_role_identity", "development_role_identity"}
OPTIONAL_METADATA = {"profiling", "logging", "resume_keep_count", "trace_manifest_plan", "initial_development_check"}


def _requirements(recipe, source_idx_sha256, target_sha256):
    plan = recipe.loop_plan
    passes, offset = divmod(recipe.optimizer_steps, plan.steps_per_pass)
    per_pass = plan.steps_per_pass * recipe.batch_size if recipe.drop_last else recipe.train_rows
    if recipe.dataset.development:
        _digest(source_idx_sha256, "development.source_idx_sha256")
        _digest(target_sha256, "development.target_sha256")
    elif source_idx_sha256 is not None or target_sha256 is not None:
        raise ValueError("Final-only training cannot declare development hashes")
    return {"optimizer_steps": recipe.optimizer_steps,
        "sample_presentations": passes * per_pass + min(offset * recipe.batch_size, per_pass),
        "completed_passes": passes, "next_batch": offset, "development_rows": recipe.development_rows,
        "source_idx_sha256": source_idx_sha256, "target_sha256": target_sha256, "precision": "fp32"}


def _recipe_configuration(record):
    if "initial_development_check" in record:
        check = record["initial_development_check"]
        if (type(check) is not dict or set(check) != {"prediction_tolerance_eV", "mae_tolerance_eV"}
                or any(type(v) not in (int, float) or not 0 < v <= 1e-4 for v in check.values())):
            raise ValueError("Invalid frozen initialization prediction check")
    if "trace_manifest_plan" in record:
        from .research_memory.schemas import validate_trace_manifest_plan
        validate_trace_manifest_plan(record["trace_manifest_plan"])
    if "resume_keep_count" in record and (type(record["resume_keep_count"]) is not int or record["resume_keep_count"] < 1):
        raise ValueError("Expected a positive explicit resume_keep_count")
    if "logging" in record:
        from .training_logging import TrainingLogPolicy
        require(record['logging'] is not None, "Explicit logging configuration must be an object")
        TrainingLogPolicy.from_dict(record["logging"])
    if "profiling" in record:
        raise RuntimeError("Family execution profiling archived at git tag pre-infra-slim-20261209")
    return FamilyRecipe.from_dict({key: value for key, value in record.items()
        if key not in METADATA | OPTIONAL_METADATA})


def build_screen_recipe(mode, *, configuration, family, source_idx_sha256=None,
                        target_sha256=None, train_role_identity=None, development_role_identity=None,
                        logging=None, resume_keep_count=None):
    from .training_logging import TrainingLogPolicy
    if (type(configuration) is not FamilyRecipe
            or family != INTERFACES.get(configuration.family) or mode != configuration.mode):
        raise ValueError("Explicit matching shared family configuration is required")
    _text(train_role_identity, "train_role_identity")
    if configuration.clean_bn is not None and configuration.clean_bn.training_role_identity != train_role_identity:
        raise ValueError("Calibration training role differs from the frozen recipe")
    if configuration.dataset.development:
        _text(development_role_identity, "development_role_identity")
    elif development_role_identity is not None:
        raise ValueError("Final-only training has no development role")
    if resume_keep_count is not None and (type(resume_keep_count) is not int or resume_keep_count < 1):
        raise ValueError("Expected a positive explicit resume_keep_count")
    return {**configuration.to_dict(), "acceptance_requirements": _requirements(configuration, source_idx_sha256, target_sha256),
        "train_role_identity": train_role_identity, "development_role_identity": development_role_identity,
        "logging": TrainingLogPolicy.from_dict(logging).to_dict(),
        **({"resume_keep_count": resume_keep_count} if resume_keep_count is not None else {})}


def read_recipe(path):
    record = _json(Path(path))
    require(METADATA <= set(record), "Shared contract lacks frozen acceptance/role bindings")
    recipe = _recipe_configuration(record)
    requirements = record["acceptance_requirements"]
    require(type(requirements) is dict, "Invalid shared acceptance requirements")
    expected = _requirements(recipe, requirements.get("source_idx_sha256"), requirements.get("target_sha256"))
    require(requirements == expected, "Acceptance counters differ from the executable recipe")
    _text(record["train_role_identity"], "train_role_identity")
    if recipe.dataset.development:
        _text(record["development_role_identity"], "development_role_identity")
    elif record["development_role_identity"] is not None:
        raise ValueError("Final-only recipe contains a development role")
    if recipe.clean_bn is not None and recipe.clean_bn.training_role_identity != record["train_role_identity"]:
        raise ValueError("Calibration training role differs from contract")
    return record, recipe


def _assert_target_statistics(recipe, data):
    """Require the selected fixed-train labels to match the frozen transform."""
    observed = (float(data.target_mean_eV), float(data.target_std_eV))
    if recipe.family == "neural_atom_k1":
        # The accepted historical K1 transform is frozen as FP32 constants;
        # shared data loading intentionally computes its observation in FP64.
        import torch
        observed = tuple(float(torch.tensor(value, dtype=torch.float32).item())
                         for value in observed)
    expected = (float(recipe.target_mean_eV), float(recipe.target_std_eV))
    if not all(math.isclose(o, e, rel_tol=0.0, abs_tol=1e-12) for o, e in zip(observed, expected)):
        raise ValueError(
            "Decoded train target statistics differ from frozen recipe: "
            f"observed={observed!r}, expected={expected!r}"
        )
