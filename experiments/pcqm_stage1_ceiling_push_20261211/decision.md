# Decision: 500K distance-front ceiling push (closed 2026-12-16)

Accepted diagnostic. The `fine` front is reusable; the model recommendation is unchanged. Numbers: `PROGRESS.md`,
`results/`. Dev rows only.

- Front: `fine` improves the lt8 median distance error on two seeds (0.1720, 0.1718 A against base 0.1852, 0.1840).
- C1 on the fine front, four seeds: mean 90.59 meV against C1 91.68. Weight soup 90.33, gate <= 89.7: FAIL.
- The four seeds share the frozen front and the M2 init; averaging them gains only 0.3 meV.
- Cross-fit screen, main fold: +1.29 [+0.83, +1.76] meV, FAIL. The mirror fold trained but has no recorded reading.
- Label floor (replicate molecules): the distance error is about 13% above its floor, the gap error about 18%.

Record repair at closure: `trajectory.json` held a file path where the schema needs a cost-event ID; only that field changed, and the planned-cost record was added.
