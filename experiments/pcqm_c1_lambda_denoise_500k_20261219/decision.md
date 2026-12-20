# Decision

Prospective. Apply the fixed paired final-EMA K=1 gate in [protocol.md](protocol.md) after both arms finish.

Kaggle1 kernel 153388588 v1 (bc581d6be) ended ERROR in both lanes before engine construction. The legacy bare_backbone passed None to construct_family_model, which now reads recipe.seed. Neither lane reached an update or a resumable boundary. Reuse indep_common.patch_backbone with the original seed 42 for both lanes and restart Stage 3 from the same accepted files. Local strict loading of both files, frozen M1 and ExpectedEngine construction passed. The prospective comparison is unchanged.
