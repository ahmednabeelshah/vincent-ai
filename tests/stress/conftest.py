"""Stress tests are slow: they are skipped unless selected with `-m stress` or VINCENT_STRESS=1.
Metrics recorded via the `stress_record` fixture are written to $VINCENT_STRESS_OUT (JSON) at session end."""
import json
import os

import pytest

_RESULTS = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "stress: slow large-scale stress test (run with -m stress or VINCENT_STRESS=1)")


def pytest_collection_modifyitems(config, items):
    markexpr = config.getoption("-m") or ""
    if os.environ.get("VINCENT_STRESS") == "1" or "stress" in markexpr:
        return
    skip = pytest.mark.skip(reason="stress test: run with -m stress or VINCENT_STRESS=1")
    for it in items:
        if "stress" in it.keywords:
            it.add_marker(skip)


@pytest.fixture
def stress_record(request):
    def rec(**kw):
        _RESULTS.setdefault(request.node.name, {}).update(kw)
    return rec


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("VINCENT_STRESS_OUT")
    if out and _RESULTS:
        with open(out, "w") as f:
            json.dump(_RESULTS, f, indent=1, sort_keys=True)
