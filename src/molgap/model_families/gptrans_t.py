"""GPTrans-T on the shared family session."""
from ..common.spec import AddonContract, FamilyContract, FamilyExecution


FAMILY = FamilyContract(
    "gptrans_t", "2", "molgap.family_recipe_run", "shared-family-training",
    "ogb-atom9-bond3-shortest-path-cap20", ("train",), "frozen-family-pass-order",
    "frozen-train-mean-sample-std", optional_roles=("development",), allow_any_seed=True,
    execution=FamilyExecution("molgap.family_recipe_run", prepared_loader=True, substrate=True,
                              backbone="molgap.family_model_ops:make_gptrans_backbone"),
)


# Replacement groups are exclusive.
ADDONS = {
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
}
