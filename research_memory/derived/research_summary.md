# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 417
- Evidence without trajectory: 0

## Trajectories
- CLOSED: 91
- INCONCLUSIVE: 41
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 128
- NO_TRAIN: 106
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 23
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1508
- Coarse historical role records: 1855
- Repeatedly selected role identities: 55

## Cost
- Native cost: 548 hardware/unit rows over 137 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 972
- Cost-event coverage: 417/428 trajectories; incomplete native measurement=377

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 243
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 377
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 87
- [WARN] trajectory_without_v5_evidence: 11
