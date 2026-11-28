"""Typed execution recipes for the shared K1/GPTrans trainer.

This is an executable configuration, not a replacement V5/RML schema or a
resource/role release. Platform names and mount paths do not select algorithms.
"""
from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass, fields
import math

from .family_training_core import LoopPlan
from .family_training_data import DatasetSelection
from .screen_policy import canonical_fingerprint
from .k1_execution_backend import K1ExecutionConfig
from .family_training_state import CalibrationPolicy
from .foreach_ema import BATCH_SCALED_EMA_DECAYS, EMA_DECAYS


RECIPE_FORMAT = "molgap-family-training-recipe-v1"
ADAMW_BETAS = (.9, .999)
ADAMW_EPSILON = 1e-8
from .experiment_execution import shared_training_adapters
from .family_training_policy import mode_policy

# Reviewed normalization owners. Recipes name the kind; classes stay in code.
NORM_MODULE_TYPES = {"LayerNorm": "LayerNorm", "BatchNorm": "_BatchNorm"}


def optimizer_identity(record):
    return canonical_fingerprint({"recipe": {k: record[k] for k in (
        "learning_rate", "weight_decay", "gradient_clip", "no_decay_modules", "optimizer") if k in record},
        "policy": {k: record["execution_policy"][k] for k in (
            "adamw_betas", "adamw_epsilon", "muon", "soap") if k in record["execution_policy"]}})


def ema_label(decay):
    """One stable text key for a decay in checkpoints, artifacts and roles."""
    return repr(float(decay))


def aux_ema_names(decay):
    label = ema_label(decay)
    slug = label.replace(".", "p")
    return (label, slug, f"selected_model_ema_{slug}", f"predictions_ema_{slug}",
            f"selected_model_ema{label}.pt", f"development_predictions_ema{label}.pt", f"ema_{slug}_dev_metric")


AUX_EMA_ROLES = {d: aux_ema_names(d)[2:4] for d in EMA_DECAYS}
AUX_EMA_FILES = tuple(f for d in EMA_DECAYS for f in aux_ema_names(d)[4:6])


MODES = {family: tuple(dict.fromkeys(("reference", *(entry.mode for entry in adapter.addons))))
    for family, adapter in shared_training_adapters().items()}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid integer: " + name)


def _number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError("Invalid finite number: " + name)


@dataclass(frozen=True)
class ScheduleSpec:
    kind: str
    total_units: int
    minimum_lr: float = 1e-6
    warmup_units: int = 0
    reference_epochs: int = 60

    def __post_init__(self):
        if self.kind not in {"cosine_epoch", "cosine_step", "warmup_cosine_epoch",
                             "four_stage_warmup_cosine_step"}:
            raise ValueError("Unsupported frozen schedule")
        _integer(self.total_units, "schedule.total_units")
        _number(self.minimum_lr, "schedule.minimum_lr")
        _integer(self.warmup_units, "schedule.warmup_units", 0)
        _integer(self.reference_epochs, "schedule.reference_epochs")
        if self.kind.startswith("cosine_") and self.warmup_units != 0:
            raise ValueError("Cosine schedule has no warmup")
        if self.kind == "warmup_cosine_epoch" and not 0 < self.warmup_units < self.total_units:
            raise ValueError("Epoch warmup must leave a cosine tail")
        if self.kind == "four_stage_warmup_cosine_step" and (
                self.warmup_units != 4 or self.reference_epochs <= 4 or
                math.ceil(self.total_units * 4 / self.reference_epochs) >= self.total_units):
            raise ValueError("Four-stage warmup requires four stages and a positive prefix")

    @property
    def epoch_based(self):
        return self.kind.endswith("epoch")

    def pre_update_lr(self, unit, peak_lr):
        """Exact existing GPTrans warmup/cosine policies, parameterized by budget."""
        if type(unit) is not int:
            raise ValueError("Schedule unit must be an exact integer")
        if self.kind == "warmup_cosine_epoch":
            if not 0 <= unit < self.total_units:
                raise ValueError("Epoch is outside the frozen schedule")
            if unit < self.warmup_units:
                return peak_lr * float(unit + 1) / self.warmup_units
            progress = float(unit - self.warmup_units) / max(1, self.total_units - self.warmup_units - 1)
        elif self.kind == "four_stage_warmup_cosine_step":
            if not 1 <= unit <= self.total_units:
                raise ValueError("Step is outside the frozen schedule")
            warmup_steps = math.ceil(self.total_units * 4 / self.reference_epochs)
            if unit <= warmup_steps:
                stage = min(4, math.ceil(unit * self.reference_epochs / self.total_units))
                return peak_lr * stage / 4
            progress = (unit - warmup_steps) / (self.total_units - warmup_steps)
        else:
            raise ValueError("Post-update cosine is owned by the native Torch scheduler")
        return self.minimum_lr + (peak_lr - self.minimum_lr) * .5 * (1 + math.cos(math.pi * progress))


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
    k1_execution: K1ExecutionConfig | None = None
    addons: tuple[dict, ...] = ()
    clean_bn: CalibrationPolicy | None = None
    resume_chunks: bool = False
    development_reports: tuple[str, ...] = ()
    no_decay_modules: tuple[str, ...] = ()
    auxiliary_ema_decays: tuple[float, ...] = ()
    optimizer: str = "adamw"
    precision: str = "fp32"
    _frozen_read: InitVar[bool] = False

    def __post_init__(self, _frozen_read):
        from .experiment_spec import _digest
        # Not a serialized field; replace() carries this read-only parsing mode
        # into the existing probe projections without changing recipe identity.
        object.__setattr__(self, "_frozen_read", _frozen_read)
        if self.family not in MODES or (not _frozen_read and self.mode not in MODES[self.family]):
            raise ValueError("Unknown executable family/addon mode")
        if self.optimizer not in {"adamw", "k1-muon-adamw-fp32-v1", "k1-muon-batched-adamw-fp32-v1", "k1-soap-adamw-fp32-v1"}:
            raise ValueError("Unsupported frozen optimizer")
        if self.optimizer != "adamw" and (self.family != "neural_atom_k1" or
                self.mode not in {"reference", "composed"} or self.no_decay_modules):
            raise ValueError("K1 hybrid optimizers require reference/composed mode and uniform weight decay")
        from .common.spec import _text, _addon_declaration
        _text(self.mode, "mode")
        if type(self.resume_chunks) is not bool:
            raise ValueError("Resume chunk selection must be an exact boolean")
        if type(self.addons) is not tuple or (self.mode == "composed") != bool(self.addons):
            raise ValueError("Ordered slot addons require the explicit composed mode")
        if self.addons:
            if _frozen_read:
                for addon in self.addons:
                    _addon_declaration(addon)
            else:
                from .shared_model_adapter import validate_family_addons
                validate_family_addons(self.family, self.addons)
        if self.k1_execution is not None and (self.family != "neural_atom_k1" or
                type(self.k1_execution) is not K1ExecutionConfig):
            raise ValueError("K1 execution options require the typed K1 family")
        _integer(self.seed, "seed", 0)
        if self.seed > 2**32 - 1:
            raise ValueError("Seed exceeds the supported RNG range")
        _digest(self.initialization_sha256, "initialization_sha256")
        if type(self.dataset) is not DatasetSelection or type(self.schedule) is not ScheduleSpec:
            raise TypeError("Typed dataset and schedule are required")
        cycle = None if _frozen_read else mode_policy(self.family, self.mode).input_sidecar_required
        if cycle is not None and cycle != (self.input_sidecar is not None):
            raise ValueError("Only the common-cycle mode requires a pinned input sidecar")
        if self.input_sidecar is not None and (type(self.input_sidecar) is not DatasetSelection or
                self.input_sidecar.development != self.dataset.development):
            raise ValueError("Sidecar roles differ from selected fixed-data roles")
        for key in ("train_rows", "optimizer_steps", "checkpoint_every", "finite_check_every", "batch_size"):
            _integer(getattr(self, key), key)
        _integer(self.development_rows, "development_rows", 0)
        demol_droppath = self.mode in {"demol_cin_droppath", "demol_cin_droppath_fixed"}
        if self.batch_size not in ((128, 256, 512) if demol_droppath else (128,)):
            raise ValueError("Unsupported physical batch for the selected mode")
        if self.precision not in (("fp32", "fp16", "bf16") if demol_droppath else ("fp32",)):
            raise ValueError("Unsupported precision for the selected mode")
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
        ema_decays = (*EMA_DECAYS, *BATCH_SCALED_EMA_DECAYS) if demol_droppath else EMA_DECAYS
        if self.ema_decay is not None and (type(self.ema_decay) not in (float, int) or self.ema_decay not in ema_decays):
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
                or any(type(v) not in (float, int) or v not in EMA_DECAYS or v == self.ema_decay for v in self.auxiliary_ema_decays)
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
            "cpu_layout": self.mode != "demol_cin_droppath_fixed" and self.precision == "fp32"
                          and self.batch_size == 128,
            "precision": self.precision, "tf32": False,
            "optimizer": "native-adamw" if self.family == "neural_atom_k1" else "foreach-adamw",
            "adamw_betas": list(ADAMW_BETAS), "adamw_epsilon": ADAMW_EPSILON,
            "ema": "bound-foreach" if self.ema_decay is not None else None,
            "torch_version": self.torch_version}
        if self.k1_execution is not None:
            policy["k1_execution"] = self.k1_execution.to_dict()
        if self.optimizer in {"k1-muon-adamw-fp32-v1", "k1-muon-batched-adamw-fp32-v1"}:
            from .k1_muon import MUON_POLICY
            policy.update(optimizer=self.optimizer, muon=dict(MUON_POLICY))
            if self.optimizer == "k1-muon-batched-adamw-fp32-v1":
                policy["muon"]["execution"] = "shape-batched-bmm-v1"
        elif self.optimizer == "k1-soap-adamw-fp32-v1":
            from .k1_soap import SOAP_POLICY
            policy.update(optimizer=self.optimizer, soap=dict(SOAP_POLICY))
        if self.no_decay_modules:
            policy["weight_decay_exempt"] = list(self.no_decay_modules)
        if self.auxiliary_ema_decays:
            policy["auxiliary_ema"] = [ema_label(v) for v in self.auxiliary_ema_decays]
        return policy

    def to_dict(self):
        values = asdict(self)
        if self.optimizer == "adamw": values.pop("optimizer")
        if self.precision == "fp32": values.pop("precision")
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
    def from_dict(cls, record, *, _frozen_read=False):
        expected = {field.name for field in fields(cls)} | {"format", "execution_policy"}
        for name in ("input_sidecar", "k1_execution", "addons", "clean_bn", "resume_chunks",
                     "development_reports", "no_decay_modules", "auxiliary_ema_decays", "optimizer", "precision"):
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
            if "k1_execution" in values:
                values["k1_execution"] = K1ExecutionConfig.from_dict(values["k1_execution"])
            if "addons" in values:
                if type(values["addons"]) is not list:
                    raise ValueError("Ordered addons must be a list")
                values["addons"] = tuple(values["addons"])
            if "clean_bn" in values:
                values["clean_bn"] = CalibrationPolicy.from_dict(values["clean_bn"])
        except TypeError as exc:
            raise ValueError("Unknown dataset/schedule fields") from exc
        recipe = cls(**values, _frozen_read=_frozen_read)
        if canonical_fingerprint(record["execution_policy"]) != canonical_fingerprint(recipe.execution_policy):
            raise ValueError("Execution policy differs from the accelerated family default")
        return recipe
