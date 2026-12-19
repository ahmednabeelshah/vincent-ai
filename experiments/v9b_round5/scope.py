"""Fail-closed input boundary for hosted/public fixture execution.

This is a code-level defense in depth, not private runner authorization.
"""
import os


def require_fixture_scope(fixture, *, plan=None, workstation_gib=0):
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    profile = os.environ.get("VINCENT_CPU_PROFILE") == "github-public"
    if actions or profile:
        # No actual-model execution from Actions is admitted by this branch,
        # including an accidentally selected bounded/default CPU profile.
        if not fixture:
            raise ValueError("private volume denied on GitHub Actions")
        if plan is not None and "blocked_hashes" in plan:
            raise ValueError("external blocked fingerprints denied on GitHub Actions")
        if workstation_gib:
            raise ValueError("workstation override denied on GitHub Actions")
