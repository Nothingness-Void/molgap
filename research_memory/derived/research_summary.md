# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 435
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 44
- INFRASTRUCTURE_ONLY: 14
- NEGATIVE_UNDER_CONTRACT: 137
- NO_TRAIN: 106
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 29
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1610
- Coarse historical role records: 1961
- Repeatedly selected role identities: 55

## Cost
- Native cost: 604 hardware/unit rows over 151 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 1032
- Cost-event coverage: 438/449 trajectories; incomplete native measurement=398

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 264
- [WARN] historical_partial_record: 25
- [WARN] incomplete_native_cost_measurement: 398
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 90
- [WARN] trajectory_without_v5_evidence: 14
