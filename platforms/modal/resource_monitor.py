"""Read-only: this month's Modal cost per account against its cap (`platforms/local/resources.py --modal`)."""
from . import adapter


def collect(alert):
    alerts, rows = [], {}
    for name, entry in adapter._accounts().items():
        out, cap = adapter._bridge("billing", {}, name), entry.get("monthly_cap_usd")
        if not out.get("ok"):
            alerts.append(alert("quota_unreadable", name, out.get("error")))
            continue
        rows[name] = {"month_usd": out["month_usd"], "cap_usd": cap}
        if cap and cap - out["month_usd"] < 5:
            alerts.append(alert("low_balance", name, f"${out['month_usd']:.2f} of ${cap} used this month"))
    return alerts, {"accounts": rows}
