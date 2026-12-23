# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 436
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 44
- INFRASTRUCTURE_ONLY: 14
- NEGATIVE_UNDER_CONTRACT: 138
- NO_TRAIN: 106
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 29
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1616
- Coarse historical role records: 1967
- Repeatedly selected role identities: 55

## Cost
- Native cost: 604 hardware/unit rows over 151 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 1035
- Cost-event coverage: 439/450 trajectories; incomplete native measurement=399

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 265
- [WARN] historical_partial_record: 25
- [WARN] incomplete_native_cost_measurement: 399
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 90
- [WARN] trajectory_without_v5_evidence: 14
