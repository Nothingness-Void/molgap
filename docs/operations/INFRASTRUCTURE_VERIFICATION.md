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
.venv\Scripts\python.exe platforms/local/run.py --module molgap.local_testing -- --list
.venv\Scripts\python.exe platforms/local/run.py --profile D:/molgap-machine-profile.json --module molgap.local_testing -- --scope train --scope resume -- -q
```

[local_testing.py](../../src/molgap/local_testing.py) owns the scopes (`runtime`, `package`, `prepare`,
`train`, `submit`, `accept`, `resume`). Use plain pytest for a lower-level invariant. Leave
`--basetemp` unset so the launcher removes its temporary files. A `-k` or skipped run is partial.

## Keep the suite small

1. Reproduce a failure in the nearest existing flow first; fix the owner and strengthen that test.
2. Add a test only when the same failure returns or a new behaviour or IO boundary appears; delete one
   with nothing left to protect. Routine config changes add none.
3. Substitute only external boundaries (network, accelerator, clock, injected IO faults); keep the real
   loader, kernel, optimizer and checkpoint owners.
4. Assert observable outcomes with an independent expectation (exact updates and samples, continuous
   versus resumed state).

## Report

Say what ran (checkout, extracted package or real candidate), which events occurred and what was
substituted. Passing fixtures never mean "ready to submit". Before a submission run a few small steps
of the exact submitted code, with one pause and resume if the job can be interrupted; no full-chain
rehearsal. Do not run extra cloud jobs to replace a missing local check.
