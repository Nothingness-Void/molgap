# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 411
- Evidence without trajectory: 0

## Trajectories
- ACTIVE: 1
- CLOSED: 91
- INCONCLUSIVE: 41
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 124
- NO_TRAIN: 104
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 23
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1483
- Coarse historical role records: 1820
- Repeatedly selected role identities: 55

## Cost
- Native cost: 512 hardware/unit rows over 128 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 960
- Cost-event coverage: 412/423 trajectories; incomplete native measurement=372

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 238
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 372
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 88
- [WARN] trajectory_without_v5_evidence: 12
