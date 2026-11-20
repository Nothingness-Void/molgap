# Decision

Interim, written 2026-11-20 JST before closure. The outcome labels and the bootstrap interval are set by the strict acceptance step; the facts below are read from the retrieved canonical traces.

## Facts
- Both arms completed 60 passes (234,360 steps, 29,998,080 presentations) over two Kaggle sessions (`v1` to pass 40, `v2` to pass 60).
- Dev EMA 0.999 MAE, 50K internal development: pass 60 control 101.482, candidate 101.169 meV (-0.314). Lowest-EMA snapshot over the 60 trace points (to be confirmed against `selected_model.pt` by the strict diagnosis): control pass 51 at 101.279, candidate pass 44 at 100.622 meV (-0.657).
- At pass 40 the delta was -1.717 meV; it faded by pass 60 (last passes -0.2 to -0.6 meV).
- Cost and role audit: not yet drafted.

## Gate
Frozen in [protocol.md](protocol.md): candidate minus control `<= -3.0` meV on the selected EMA dev MAE, and paired 95% upper bound `< 0`. The point estimate (-0.657 meV selected, -0.314 meV at pass 60) misses it; READY and POSITIVE_UNDER_CONTRACT are excluded whatever the interval says. The terminal label (`NEGATIVE_UNDER_CONTRACT` or `POSITIVE_BELOW_GATE`, by whether the interval excludes zero) follows the diagnosis.

## Scope
One seed (42), one init per arm, 500K. No tail or official score is implied.

Order of operations: this file is hash-bound at closure. Replace the interim sections with the final outcome and attribution BEFORE running the closing accept_run command; never edit it afterwards.
