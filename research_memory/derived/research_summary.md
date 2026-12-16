# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 399
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 2
- CLOSED: 91
- INCONCLUSIVE: 39
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 120
- NO_TRAIN: 101
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 20
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1462
- Coarse historical role records: 1763
- Repeatedly selected role identities: 55

## Cost
- Native cost: 464 hardware/unit rows over 116 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 935
- Cost-event coverage: 401/412 trajectories; incomplete native measurement=361

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 227
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 361
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 83
- [WARN] trajectory_without_v5_evidence: 13
