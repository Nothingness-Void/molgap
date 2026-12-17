"""Pair and lane files for a Kaggle experiment config that has none (U3).

A config may keep its own <exp>/pair.json (and <exp>/<arm>/arm.json); `build` writes them only when absent. A contract arm's lane runs its own entry --config; any other
arm runs platforms/ims/family_recipe_run.py on its frozen recipe. A config with "cpu_test": true gets CPU family lanes (--accelerator cpu)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

SHARED_ENTRY = "platforms/ims/family_recipe_run.py"
ID = re.compile(r"^[A-Za-z0-9_-]{6,50}$")


def kaggle_cfg(spec: dict) -> dict:
    platform = spec.get("platform")
    return (platform.get("kaggle") if isinstance(platform, dict) else None) or spec.get("kaggle") or {}


def stated_ids(spec: dict) -> tuple[str | None, str | None]:
    """owner and slug the config itself states: submit.owner/slug, else kaggle.kernel ("owner/slug")."""
    sub = spec.get("submit") or (spec.get("contract") or {}).get("submit") or {}
    owner, _, slug = str(kaggle_cfg(spec).get("kernel") or "").partition("/")
    return sub.get("owner") or owner or None, sub.get("slug") or slug or None


def _policy_module_files(recipe: str, repo: Path) -> list[str]:
    """The mode's policy hook is imported by name at run time, so the packed source must carry its file."""
    from molgap.experiment_execution import shared_training_adapters
    try:
        data = json.loads((repo / recipe).read_text(encoding="utf-8"))
        hooks = {e.policy_hook for e in shared_training_adapters()[data["family"]].addons if e.mode == data["mode"] and e.policy_hook}
    except (OSError, ValueError, KeyError):  # a recipe held elsewhere (a dry-run copy) names no hook to pack
        return []
    return [f"src/{h.split(':')[0].replace('.', '/')}.py" for h in sorted(hooks)]


def _recipe(exp_dir: Path, repo: Path, arm_id: str, shared: dict) -> str:
    found = sorted(exp_dir.glob(f"generated/*/{arm_id}/recipe.json"), key=lambda p: (p.stat().st_mtime, p.as_posix()))
    if found:
        return found[-1].relative_to(repo).as_posix()
    if shared.get("recipe_ref"):
        return str(shared["recipe_ref"])
    raise ValueError(f"arm {arm_id}: no generated recipe and no shared.recipe_ref; no lane can be built")


def lane(spec: dict, exp_dir: Path, repo: Path, arm_id: str) -> dict:
    shared, kg, own = spec.get("shared") or {}, kaggle_cfg(spec), ((spec.get("contract") or {}).get("arms") or {}).get(arm_id)
    if own:  # a contract arm brings its own script: entry --config <config>
        return {"arm_id": arm_id, "entry": own["entry"], "args": ["--config", "{source}/" + own["config"]], "extra_source_files": [own["config"]]}
    recipe = _recipe(exp_dir, repo, arm_id, shared)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=False).stdout.strip() or "unknown"
    args = ["--recipe", "{source}/" + recipe, "--input-root", "{dataset:fixed}", "--output", "{arm_out}", "--phase", "train",
            "--no-preflight-receipt", "--source-commit", head, "--cpus", "2", "--wall-s", "{wall_seconds}"]
    if spec.get("cpu_test"):  # route test: a CPU kernel (4 cores, no accelerator); the recipe itself is a few steps
        args[args.index("--cpus") + 1:args.index("--cpus") + 2] = ["4", "--accelerator", "cpu", "--training-workers", "0"]
        if spec.get("cpu_test_pause_step"):  # pause once at this step; the resume run passes it again and is not paused
            args += ["--max-steps", str(spec["cpu_test_pause_step"])]
    out = {"arm_id": arm_id, "entry": SHARED_ENTRY, "args": args, "extra_source_files": [recipe, *_policy_module_files(recipe, repo)],
           "data_preset": "pcqm500k" if "500k" in " ".join([exp_dir.name, *kg.get("datasets", ())]).lower() else "pcqm100k"}
    state = Path(str(shared.get("initial_state_ref") or "")).name  # the frozen state travels in the config's source dataset
    if state and kg.get("source_dataset"):
        out["datasets"] = {"src": {"ref": kg["source_dataset"], "witness": state}}
        args += ["--initial-state", "{dataset:src}/" + state]
    if (spec.get("profile") or {}).get("estimated_wall_hours"):
        out["est_hours"] = spec["profile"]["estimated_wall_hours"]
    return out


def build(spec: dict, exp_dir: Path, arm_ids: list[str], repo: Path, out_dir: Path, owner: str, slug: str, resume: bool = False) -> Path:
    """Write pair file and one arm file per arm under out_dir (never overwriting); resume lanes continue the kernel's own outputs."""
    sfx = "_resume" if resume else ""
    ref = lambda p: p.relative_to(repo).as_posix() if p.is_relative_to(repo) else p.as_posix()  # noqa: E731
    lanes = []
    for aid in arm_ids:
        hand = exp_dir / aid / "arm.json"
        if not resume and hand.is_file():
            lanes.append(ref(hand))
            continue
        own = out_dir / aid / f"arm{sfx}.json"
        if not own.is_file():
            body = json.loads(hand.read_text(encoding="utf-8")) if hand.is_file() else lane(spec, exp_dir, repo, aid)
            body["arm_id"] = aid
            if resume:
                body["resume"] = {"kernel": slug}
            own.parent.mkdir(parents=True, exist_ok=True)
            own.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
        lanes.append(ref(own))
    pair = out_dir / f"pair{sfx}.json"
    if not pair.is_file():
        title, cap = kaggle_cfg(spec).get("title"), (spec.get("authority") or {}).get("allocation_wall_limit_seconds")
        pair.write_text(json.dumps({"owner": owner, "slug": slug, **({"title": title} if title else {}),
                                    **({"wall_cap_hours": round(cap / 3600, 2)} if cap else {}), "lanes": lanes}, indent=1) + "\n", encoding="utf-8")
    return pair
