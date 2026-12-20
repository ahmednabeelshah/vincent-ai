
import pytest

from experiments.qwen480 import ci_run


def test_full_request_requires_checkpoint():
    request = {
        "stage": "full",
        "timeout_minutes": 30,
        "args": ["--deadline-minutes", "25"],
    }
    with pytest.raises(AssertionError, match="requires identity-bound"):
        ci_run.validate(request)


def test_equal_inner_and_outer_deadlines_are_rejected():
    request = {
        "stage": "full",
        "timeout_minutes": 25,
        "args": ["--checkpoint", "--deadline-minutes", "25"],
    }
    with pytest.raises(AssertionError, match="must exceed inner deadline"):
        ci_run.validate(request)


def test_insufficient_finalization_margin_is_rejected():
    request = {
        "stage": "full",
        "timeout_minutes": 27,
        "args": ["--checkpoint", "--deadline-minutes", "25"],
    }
    with pytest.raises(AssertionError, match="at least 3m"):
        ci_run.validate(request)


def test_resumable_full_request_with_margin_is_accepted():
    request = {
        "stage": "full",
        "timeout_minutes": 30,
        "args": ["--checkpoint", "--deadline-minutes", "25"],
    }
    assert ci_run.validate(request) == ["--checkpoint", "--deadline-minutes", "25"]


def test_historical_failed_request_004_contract_is_rejected_without_running_it():
    # Preserve the known historical request shape as an inline fixture. The
    # request file is intentionally not required in this isolated branch, and
    # this test must never submit or execute the consumed authorization.
    request = {
        "stage": "full",
        "timeout_minutes": 25,
        "args": ["--deadline-minutes", "25"],
    }
    with pytest.raises(AssertionError, match="requires identity-bound"):
        ci_run.validate(request)
