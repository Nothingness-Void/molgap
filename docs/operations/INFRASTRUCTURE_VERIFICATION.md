# Infrastructure verification

Which tests to run, and what a passing check does and does not prove.

| Evidence | Establishes | Does not establish |
|---|---|---|
| Focused unit check | one invariant | a whole training or submission flow |
| Local workflow test | the real owners that fixture uses | the candidate's frozen package or native runtime |
| Package release check | identity, dependencies, inputs | unexecuted trainer paths or GPU behaviour |
| Native preflight | that source, recipe, data, runtime and those updates | later boundaries or scientific quality |

## Select the tests

```powershell
.venv\Scripts\python.exe scripts/run_suite.py --changed
```

It runs the tests the change can affect (`--list` previews them); the full suite runs once, before a
push. Use plain pytest for one invariant. Leave `--basetemp` unset so temporary files are removed. A
`-k` or skipped run is partial.

## Keep the suite small

1. Reproduce a failure in the nearest existing flow first; fix the owner and strengthen that test.
2. Substitute only external boundaries (network, accelerator, clock, injected IO faults); keep the real
   loader, kernel, optimizer and checkpoint owners.
3. Assert observable outcomes with an independent expectation (exact updates and samples, continuous
   versus resumed state).

## Report

Say what ran (checkout, extracted package or real candidate), which events occurred and what was
substituted.
