"""Tests for the observability layer."""
import pytest
from migrator.contracts import TraceEntry, TestReport
from migrator.observability import TraceLogger, mask_secrets


def test_mask_secrets():
    text = "api_key=sk-abc123def456ghi789jkl012mno345pqr678"
    masked = mask_secrets(text)
    assert "sk-abc123" not in masked
    assert "***" in masked


def test_mask_password():
    text = "password=mysecret123"
    masked = mask_secrets(text)
    assert "mysecret123" not in masked


def test_mask_bearer():
    text = "Authorization: Bearer abc123token456"
    masked = mask_secrets(text)
    assert "abc123token456" not in masked


def test_trace_logger(tmp_path):
    logger = TraceLogger(trace_dir=str(tmp_path / "traces"), mask=True)
    entry = logger.log_step(
        run_id="r1",
        unit_id="u1",
        step="translate",
        model="gpt-4o-mini",
        tokens_in=100,
        tokens_out=50,
        cost=0.001,
        result_summary="Translated foo",
    )
    assert entry.run_id == "r1"
    assert entry.step == "translate"
    # File should be written
    trace_files = list((tmp_path / "traces").glob("*.json"))
    assert len(trace_files) == 1


def test_trace_query():
    logger = TraceLogger(trace_dir="/tmp/test_traces", mask=False)
    logger.log_step(run_id="r1", unit_id="u1", step="retrieve")
    logger.log_step(run_id="r1", unit_id="u1", step="translate")
    logger.log_step(run_id="r1", unit_id="u2", step="translate")

    results = logger.query(run_id="r1", step="translate")
    assert len(results) == 2

    results = logger.query(run_id="r1", unit_id="u1")
    assert len(results) == 2


def test_trace_summary():
    logger = TraceLogger(trace_dir="/tmp/test_traces2", mask=False)
    logger.log_step(run_id="r1", unit_id="u1", step="retrieve", cost=0.01)
    logger.log_step(run_id="r1", unit_id="u1", step="translate", cost=0.02)
    summary = logger.summary("r1")
    assert summary["total_cost"] == pytest.approx(0.03)
    assert summary["total_entries"] == 2
    assert summary["steps"]["translate"] == 1
