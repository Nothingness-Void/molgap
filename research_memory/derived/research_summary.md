# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 439
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 44
- INFRASTRUCTURE_ONLY: 15
- NEGATIVE_UNDER_CONTRACT: 139
- NO_TRAIN: 106
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 31
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1637
- Coarse historical role records: 1986
- Repeatedly selected role identities: 55

## Cost
- Native cost: 616 hardware/unit rows over 154 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 1049
- Cost-event coverage: 443/454 trajectories; incomplete native measurement=403

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 269
- [WARN] historical_partial_record: 26
- [WARN] incomplete_native_cost_measurement: 403
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 91
- [WARN] trajectory_without_v5_evidence: 15
