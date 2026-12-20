# MolGap Research Memory Summary

## Evidence
- Validated V5 evidence: 416
- Evidence without trajectory: 0

## Trajectories
- CLOSED: 91
- INCONCLUSIVE: 41
- INFRASTRUCTURE_ONLY: 13
- NEGATIVE_UNDER_CONTRACT: 128
- NO_TRAIN: 105
- POSITIVE_BELOW_GATE: 16
- POSITIVE_UNDER_CONTRACT: 23
- STOP_FOR_COST: 10

## Transfer
- READY_FOR_DESKTOP valid: 0
- READY blocked/invalid: 0
- Missing references: 0

## Roles
- Explicit role events: 1507
- Coarse historical role records: 1849
- Repeatedly selected role identities: 55

## Cost
- Native cost: 540 hardware/unit rows over 135 hardware ids; per-row totals are in `research_summary.json` under `cost.totals_by_hardware`
- Measurement-missing cost events: 970
- Cost-event coverage: 416/427 trajectories; incomplete native measurement=376

## Screening Backtest
- Status: available
- Eligible traces: 122
- Excluded traces: 63

## Memory Gaps
- [INFO] trace_unavailable_for_backtest: 242
- [WARN] historical_partial_record: 24
- [WARN] incomplete_native_cost_measurement: 376
- [WARN] missing_cost_event: 11
- [WARN] missing_explicit_role_identity: 87
- [WARN] trajectory_without_v5_evidence: 11
