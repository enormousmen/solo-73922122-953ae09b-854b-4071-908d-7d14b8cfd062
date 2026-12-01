"""Unit tests for the lock-free auto driver and slow-worker simulation.

These complement the real-server HTTP tests in test_concurrency_http.py:
they exercise the FastAPI app in-process (fast, no network) for request
validation, the simulated compute delay, and the one-commit-per-batch
guarantee under the new threaded driver.
"""

import threading
import time

from fastapi.testclient import TestClient

from app.main import app, _roundtrip
from app.coordinator import Run


def _new_run(client, **kwargs):
    r = client.post("/runs", json=kwargs)
    assert r.status_code == 201, r.text
    return r.json()["run_id"]


def test_create_run_rejects_unknown_worker_delay():
    client = TestClient(app)
    r = client.post(
        "/runs", json={"num_workers": 2, "worker_delay_seconds": {"worker-7": 1.0}}
    )
    assert r.status_code == 422


def test_create_run_rejects_out_of_range_delay():
    client = TestClient(app)
    assert (
        client.post(
            "/runs", json={"worker_delay_seconds": {"worker-0": -0.1}}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/runs", json={"worker_delay_seconds": {"worker-0": 61.0}}
        ).status_code
        == 422
    )


def test_delay_is_exposed_in_public_state():
    client = TestClient(app)
    run_id = _new_run(
        client, num_workers=3, worker_delay_seconds={"worker-2": 0.25}
    )
    body = client.get(f"/runs/{run_id}").json()
    assert body["worker_delay_seconds"] == {"worker-2": 0.25}


def test_roundtrip_computes_without_holding_run_lock():
    """While a slow simulated worker computes, the run lock must be acquirable."""
    run = Run(
        run_id="unit-slow",
        num_workers=3,
        worker_delay_seconds={"worker-2": 0.4},
    )
    run.prepare_batch(0)

    lock_observed_free = threading.Event()

    def drive():
        _roundtrip(run)

    thread = threading.Thread(target=drive)
    start = time.monotonic()
    thread.start()
    # The driver should be sleeping outside run.lock; acquiring it must succeed
    # promptly while the slow worker's gradient is still "computing".
    acquired = run.lock.acquire(timeout=0.2)
    if acquired:
        run.lock.release()
        lock_observed_free.set()
    thread.join()
    assert lock_observed_free.is_set()
    assert time.monotonic() - start >= 0.3
    with run.lock:
        # Batch 0 has 4 samples across 3 shards; one round reports all of them,
        # which commits the batch exactly once and prepares batch 1.
        assert len(run.history) == 1
        assert run.committed_samples == 4
        assert run.batch_index == 1


def test_step_endpoint_reports_summary_and_state():
    client = TestClient(app)
    run_id = _new_run(client, num_workers=3)
    body = client.post(f"/runs/{run_id}/step").json()
    assert set(body) >= {"rounds", "attempted", "accepted", "stale", "state"}
    assert body["rounds"] == 1
    assert body["accepted"] == 3
    assert body["stale"] == 0
    assert body["state"]["committed_samples"] == 4


def test_auto_run_with_slow_worker_matches_reference_in_process():
    client = TestClient(app)
    run_id = _new_run(
        client, num_workers=3, worker_delay_seconds={"worker-2": 0.05}
    )
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["finished"] is True
    assert final["committed_samples"] == 30
    assert len(final["history"]) == 6
    assert final["verification"]["ok"] is True
    assert final["verification"]["max_abs_weight_diff"] <= 1e-9
