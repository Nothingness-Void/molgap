"""One data-only contract file per model family; experiment_catalog discovers them.

A file here defines FAMILY (a FamilyContract) and ADDONS, and imports only
common.spec, so parsing a Spec never imports a model implementation.
"""
