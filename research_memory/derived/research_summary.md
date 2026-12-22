# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 433
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 44
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 136
- NO_TRAIN: 106
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 28
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1598
- Coarse historical role records: 1949
- Repeatedly selected role identities: 55

## Cost
- Native cost: 596 hardware/unit rows over 149 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 1024
- Cost-event coverage: 435/446 trajectories; incomplete native measurement=395

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 261
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 395
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 89
- [WARN] trajectory_without_v5_evidence: 13
