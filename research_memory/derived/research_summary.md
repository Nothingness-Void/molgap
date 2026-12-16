# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 396
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 39
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 120
- NO_TRAIN: 100
- POSITIVE_BELOW_GATE: 15
- POSITIVE_UNDER_CONTRACT: 19
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1453
- Coarse historical role records: 1748
- Repeatedly selected role identities: 55

## Cost
- Native cost: 456 hardware/unit rows over 114 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 929
- Cost-event coverage: 398/409 trajectories; incomplete native measurement=358

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 224
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 358
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 83
- [WARN] trajectory_without_v5_evidence: 13
