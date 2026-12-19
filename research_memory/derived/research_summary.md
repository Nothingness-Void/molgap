# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 407
- Evidence without trajectory: 0

## Trajectories
- CLOSED: 91
- INCONCLUSIVE: 40
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 123
- NO_TRAIN: 102
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 23
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1468
- Coarse historical role records: 1797
- Repeatedly selected role identities: 55

## Cost
- Native cost: 488 hardware/unit rows over 122 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 951
- Cost-event coverage: 407/418 trajectories; incomplete native measurement=367

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 233
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 367
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 87
- [WARN] trajectory_without_v5_evidence: 11
