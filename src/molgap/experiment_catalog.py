"""Reviewed family/addon capabilities; parsing and IO live in common."""
from types import MappingProxyType
from .common.spec import (
    FamilyContract, FamilyExecution, AddonContract, AddonConfigField,
)


# Sealed K1, edge_state_gps and gptrans_t/1 entries are archived at git tag
# pre-infra-slim-20261209.
FAMILIES = MappingProxyType({
    ("gptrans_t", "2"): FamilyContract(
        "gptrans_t", "2", "molgap.family_training_runner", "shared-family-training",
        "ogb-atom9-bond3-shortest-path-cap20", ("train",), "frozen-family-pass-order",
        "frozen-train-mean-sample-std", optional_roles=("development",), allow_any_seed=True,
        execution=FamilyExecution("molgap.family_training_runner", "gptrans-session-v1", ("molgap.pcqm_wedge",), target_identity_in_completion=True),
    ),
})


# Replacement groups are exclusive; independent registered slots may compose.
ADDONS = MappingProxyType({
    **{
        (prefix + "_" + suffix + "_scale", "1"): AddonContract(
            family, "slot-" + suffix, "molgap.substrate_scale_addon",
            tuple(AddonConfigField(key, value=value) for key, value in (
                ("family", family), ("slot", slot), ("name", suffix + "_scale"))),
            (version,),
            execution_modes=((version, "composed"),),
            apply_hook="molgap.substrate_scale_addon:apply_addon",
        )
        for family, prefix, version in (("gptrans_t", "gptrans", "2"),)
        for suffix, slot in (("node", "pre_message"), ("aggregate", "post_aggregation"),
                             ("readout", "pre_readout"))
    },
    ("gptrans_degree_bond_local", "1"): AddonContract(
        "gptrans_t", "local-bond-architecture", "molgap.gptrans_bond_local",
        family_versions=("2",), single_addon=True,
        execution_modes=(("2", "degree_bond_local_ema999"),), policy_hook="molgap.gptrans_bond_local:policy",
    ),
    ("gptrans_degree_bond_local_pair_update_norm", "1"): AddonContract(
        "gptrans_t", "local-bond-architecture", "molgap.gptrans_bond_pair_norm",
        family_versions=("2",), single_addon=True,
        execution_modes=(("2", "degree_bond_local_pair_update_norm_ema999"),),
        policy_hook="molgap.gptrans_bond_pair_norm:policy",
    ),
    ("demol_cin_droppath", "1"): AddonContract(
        "gptrans_t", "local-bond-architecture", "molgap.demol_cin",
        family_versions=("2",), single_addon=True,
        execution_modes=(("2", "demol_cin_droppath"),), policy_hook="molgap.demol_cin:policy",
    ),
    **{
        (name, "1"): AddonContract("gptrans_t", "attention-replacement", "molgap.gptrans_variants",
            execution_modes=(("2", name),),
        )
        for name in ("pair_prenorm", "centered_logits")
    },
    **{
        (name, "1"): AddonContract("gptrans_t", "attention-replacement", "molgap.gptrans_memory",
            execution_modes=(("2", name),),
        )
        for name in ("memory_value", "memory_message")
    },
})
