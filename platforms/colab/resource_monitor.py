"""Read-only Colab accounts: CU balance, burn rate and running instances, via the plugin Python."""
from . import adapter

LOW_CU = 10


def _scan():
    out = adapter._bridge("accounts", {"bridge_timeout": 180})
    if not out.get("ok"):
        raise RuntimeError(out.get("error") or "colab-monitor plugin unavailable")
    return out["accounts"], out.get("a100_cu_per_hour")


def collect(alert):
    rows, a100 = _scan()
    if not rows:
        raise RuntimeError("no Colab account is connected to the colab-monitor plugin")
    alerts = [alert("quota_unreadable", r["id"], r["error"]) for r in rows if r["error"]]
    alerts += [alert("colab_runtime_active", r["id"], f"{len(r['active'])} running, {r['rate_hourly']} CU/h: " + ", ".join(f"{a['name']} ({a['accelerator']})" for a in r["active"]))
               for r in rows if r["active"]]
    balances = [r["balance"] for r in rows if r["balance"] is not None]
    if balances and max(balances) < LOW_CU:
        alerts.append(alert("low_balance", "colab", f"best account has {max(balances):g} CU, under {LOW_CU}"))
    return alerts, {"balance_cu": round(sum(balances), 2), "active_instances": sum(len(r["active"]) for r in rows), "a100_cu_per_hour": a100,
                    "accounts": [{k: r[k] for k in ("id", "balance", "rate_hourly", "gpus", "active", "error")} for r in rows]}


def quota_hours():
    """Hours of A100 the best single account can pay for."""
    rows, a100 = _scan()
    ok = [r for r in rows if not r.get("error") and r.get("balance") is not None]
    best = min(ok, key=lambda r: (bool(r["active"]), -r["balance"]), default=None)  # idle first, then the most CU
    return best["balance"] / a100 if best and a100 else None
