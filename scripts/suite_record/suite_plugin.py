"""pytest side of the recorder: one bucket per test and per shared fixture; deselection for --changed runs."""
import json
import os
import sys

import pytest
import sitecustomize as recorder

KEEP = os.environ.get("MOLGAP_SUITE_KEEP")
durations = {}


def pytest_collection_modifyitems(config, items):
    if KEEP:
        with open(KEEP, encoding="utf-8") as handle:
            plan = json.load(handle)
        keep, known, fresh = set(plan["keep"]), set(plan["known"]), set(plan["fresh"])
        chosen = [i for i in items
                  if i.nodeid in keep or (i.nodeid not in known and i.nodeid.split("::")[0] in fresh)]
        config.hook.pytest_deselected(items=[i for i in items if i not in chosen])
        items[:] = chosen


def _shared(name):
    recorder.note(recorder.context, f"m:fx:{name}")
    return recorder.switch(f"fx:{name}")


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef):
    previous = _shared(fixturedef.argname) if recorder.OUT and fixturedef.scope != "function" else None
    yield
    if previous is not None:
        recorder.switch(previous)


def pytest_sessionstart():
    """A session template is built once, so its bucket must be shared by every test that copies it."""
    conftest = sys.modules.get("conftest")
    if recorder.OUT and hasattr(conftest, "copy_template"):
        def copy_template(key, build, dst, _real=conftest.copy_template):
            previous = _shared(f"template-{key}")
            try:
                return _real(key, build, dst)
            finally:
                recorder.switch(previous)
        conftest.copy_template = copy_template


def pytest_runtest_logstart(nodeid):
    if os.environ.get("MOLGAP_SUITE_NOW"):  # names the test a timed-out process was in
        with open(os.environ["MOLGAP_SUITE_NOW"], "w", encoding="utf-8") as handle:
            handle.write(nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    if not recorder.OUT:
        yield
        return
    # A cached function must run again, or only its first caller is seen to depend on it.
    for module in list(sys.modules.values()):
        if recorder.relative(getattr(module, "__file__", None) or recorder.HERE):
            for value in list(vars(module).values()):
                if callable(getattr(type(value), "cache_clear", None)):
                    value.cache_clear()
    recorder.switch(item.nodeid)
    for name in getattr(item, "fixturenames", ()):
        recorder.note(item.nodeid, f"m:fx:{name}")
    yield
    recorder.switch("")


def pytest_runtest_logreport(report):
    durations[report.nodeid] = durations.get(report.nodeid, 0.0) + report.duration
    if recorder.OUT and report.when == "teardown":
        recorder.note("dur:" + report.nodeid, round(durations[report.nodeid], 3))
