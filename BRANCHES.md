# Branch routing

This file owns branch and custody navigation, not job status ([CURRENT_STATE](CURRENT_STATE.md))
or queue order ([ROADMAP](ROADMAP.md)). Fetch before comparing with a remote.

| Long-lived branch | Role |
|---|---|
| master | Stable delivery; promotion from desktop is a separate reviewed action |
| molgap-desktop | Integration, full training, official evaluation |
| molgap-server | Independent server discovery; read its own CURRENT_STATE.md |
| archive | Rejected or inactive histories; never infer live state here |

## Experiment lifecycle

Start each question on `codex/exp/<question>` in its own worktree from current `molgap-desktop`,
never from another experiment, archive or server tip. A finished job is not a decision.

| Decision | Git destination |
|---|---|
| Positive and adopted | Merge the branch into `molgap-desktop` |
| Accepted diagnostic, reusable code | Merge evidence and code; record that the recommendation is unchanged |
| Negative | Merge the history into `archive`; bring only the decision and evidence to `molgap-desktop` |
| Pending or undecided | Keep the branch or a recovery ref; a verified cold snapshot may replace the checkout |

Merge locally without asking; push only with the user's yes. Delete a temporary ref only after its
commits are reachable elsewhere.

## Keeping conclusions valid

- A dev set used for selection is not independent confirmation.
- Runs of different training length are not causal comparisons.
- Never merge `molgap-server` wholesale; take small reviewed commits and name their origin.
- Desktop and server share evidence through Git only: no heartbeat, takeover or live handoff.
- Before a full-scale launch check: frozen candidate; matching 100K/500K evidence; immutable
  reference with aligned predictions; statistical limits stated; cost on the target card; protected-role
  history; recovery and schedule plan; no earlier full run of the same thing; the user's yes.

## Retained Checkout Map

Checkouts are temporary: keep the primary one and the worktrees of active work. The
[retirement index](docs/operations/LOCAL_RETIREMENT_INDEX.json) maps an owner ID to its original HEAD,
recovery ref and custody manifest; [storage lifecycle](docs/operations/LOCAL_STORAGE_RETIREMENT.md) owns removal.
Older custody rows and deleted-ref lists: `git show docs-archive-20261124:BRANCHES.md`, each experiment's
`terminal_custody.md`, and manifests under `D:/molgap-artifacts/retirement/`.

**Kept unresolved ref:** `codex/exp/gptrans-bondlocal-pairnorm-100k` (`3bad3811f876d344373139fa3f70e9263f42697b`,
positive 100K nomination, adoption unresolved; do not merge its model or catalog code;
[custody](experiments/pcqm_gptrans_bondlocal_pairnorm_100k/terminal_custody.md)). Other open owner refs
are listed in [CURRENT_STATE](CURRENT_STATE.md).
