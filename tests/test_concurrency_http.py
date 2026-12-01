"""HTTP-level concurrency tests against a real uvicorn server.

The in-process TestClient serialises requests inside one process, so it cannot
show what happens when an auto-training request is in flight while the
operator queries the run or resizes the worker pool.  These tests boot the
actual FastAPI app on uvicorn and drive real concurrent HTTP requests, using
the simulated per-worker compute delay so that a "slow worker is still
computing its gradient" is reproducible.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from contextlib import closing

import httpx
import pytest

from app.dataset import DATASET
from app.model import slice_gradient
import numpy as np


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def server():
    """One uvicorn process for the whole test session.

    Shutdown tries graceful stdin EOF first and then signals.  Sandboxes that
    forbid signalling child processes may leave the one test server behind;
    the random ephemeral port keeps repeated runs isolated either way.
    """
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline:
            try:
                with httpx.Client(base_url=base_url, timeout=2.0) as probe:
                    if probe.get("/health").status_code == 200:
                        break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            raise RuntimeError("test uvicorn server did not start")
        yield base_url
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            for method in (proc.terminate, proc.kill):
                try:
                    method()
                    proc.wait(timeout=5)
                    break
                except (PermissionError, subprocess.TimeoutExpired):
                    continue


@pytest.fixture()
def client(server):
    with httpx.Client(base_url=server, timeout=30.0) as c:
        yield c


def _gradient_payload(lease):
    idx = lease["sample_indices"]
    w = np.asarray(lease["weights"], dtype=np.float64)
    gradient = slice_gradient(w, DATASET[idx, :4], DATASET[idx, 4])
    return {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": lease["worker_id"],
        "attempt": lease["attempt"],
        "sample_indices": idx,
        "sample_count": len(idx),
        "gradient": [float(v) for v in gradient],
    }


def test_status_and_resize_work_while_auto_training_runs(client):
    """run_to_completion must not pin the run lock for the whole run."""
    slow = 0.35
    created = client.post(
        "/runs",
        json={"num_workers": 3, "worker_delay_seconds": {"worker-2": slow}},
    ).json()
    run_id = created["run_id"]

    result = {}

    def auto_train():
        result["resp"] = client.post(f"/runs/{run_id}/run_to_completion")

    thread = threading.Thread(target=auto_train)
    start = time.monotonic()
    thread.start()

    # Wait until the auto driver has entered its first compute round.
    time.sleep(slow * 0.4)

    # The operator can still inspect the same job while gradients are in flight.
    t0 = time.monotonic()
    state = client.get(f"/runs/{run_id}")
    get_latency = time.monotonic() - t0
    assert state.status_code == 200
    assert state.json()["run_id"] == run_id
    assert state.json()["finished"] is False

    # And shrink the pool mid-batch, without waiting for the slow worker.
    t0 = time.monotonic()
    resize = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1})
    resize_latency = time.monotonic() - t0
    assert resize.status_code == 200
    body = resize.json()
    assert body["num_workers"] == 1
    assert set(body["removed_workers"]) == {"worker-1", "worker-2"}
    # Already accepted slices keep their lease; unreported ones get re-leased
    # at a bumped attempt.
    for shard in body["shards"]:
        if shard["status"] == "assigned":
            assert shard["worker_id"] == "worker-0"
            assert shard["attempt"] >= 2

    # Both operator calls must have been served immediately, not queued behind
    # the full auto-training request.
    assert get_latency < slow / 2
    assert resize_latency < slow / 2

    thread.join()
    elapsed = time.monotonic() - start
    final = result["resp"].json()
    assert result["resp"].status_code == 200
    assert final["finished"] is True
    assert final["committed_samples"] == 30
    # The same auto request kept advancing on the valid dispatches after the
    # slow worker's late gradient was dropped.
    assert final["late_reports_dropped"] >= 1
    verification = final["verification"]
    assert verification["ok"] is True
    assert verification["max_abs_weight_diff"] <= 1e-9
    # One commit per batch: exactly six batches in the fixed plan.
    assert len(final["history"]) == 6
    assert elapsed < slow * 6  # prove it did not serialize behind every delay


def test_late_gradient_from_invalidated_dispatch_never_updates_weights(client):
    """A resize re-dispatches a slice; the old lease's late report is rejected."""
    created = client.post("/runs", json={"num_workers": 3}).json()
    run_id = created["run_id"]

    # Capture the slow worker's lease before the resize, as a real worker would.
    leases = client.post(
        f"/runs/{run_id}/assign", json={"worker_id": "worker-2"}
    ).json()["assignments"]
    assert leases, "worker-2 should hold at least one slice in batch 0"
    old_lease = leases[0]
    payload = _gradient_payload(old_lease)

    # Shrink to one worker before worker-2 reports: its dispatch is invalidated.
    resize = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).json()
    re_leased = next(
        s for s in resize["shards"] if s["shard_id"] == old_lease["shard_id"]
    )
    assert (re_leased["worker_id"], re_leased["attempt"]) != (
        old_lease["worker_id"],
        old_lease["attempt"],
    )

    # The slow worker's late gradient arrives on the old attempt -> 409 stale.
    late = client.post(f"/runs/{run_id}/report", json=payload)
    assert late.status_code == 409
    assert late.json()["detail"]["reason"] == "stale_report"

    # Auto-training then finishes using only valid dispatches and still matches
    # the single-worker reference exactly.
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["finished"] is True
    assert final["counters"]["stale_reports"] >= 1
    assert final["verification"]["ok"] is True
    assert final["verification"]["max_abs_weight_diff"] <= 1e-9
    assert len(final["history"]) == 6


def test_hold_keeps_blocking_auto_run_and_reports_blocked_shard(client):
    """With a slice withheld, run_to_completion still returns the blocked slice."""
    created = client.post("/runs", json={"num_workers": 3}).json()
    run_id = created["run_id"]
    held = "b0-s1"
    assert (
        client.post(f"/runs/{run_id}/hold/{held}", json={"held": True}).status_code
        == 200
    )

    blocked = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert blocked["finished"] is False
    assert blocked["committed_samples"] == 0
    assert blocked["blocked_by_hold"] == [held]
    # The un-held slices were accepted while the held one stays outstanding.
    assert {s["shard_id"]: s["status"] for s in blocked["shards"]}[held] == "assigned"

    # Releasing the withheld slice unblocks the same job; the batch then
    # commits exactly once and the remaining batches run normally.
    released = client.post(
        f"/runs/{run_id}/hold/{held}", json={"held": False}
    ).json()
    assert released["shard"]["shard_id"] == held
    assert released["shard"]["held"] is False

    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["finished"] is True
    assert final["committed_samples"] == 30
    # One commit per batch: the previously blocked batch is present exactly once.
    assert len(final["history"]) == 6
    assert final["history"][0]["sample_indices"] == [0, 1, 2, 3]
    assert final["verification"]["ok"] is True
    assert final["blocked_by_hold"] == []


def test_resize_during_compute_then_resize_back_still_verifies(client):
    """Shrink while a worker computes, grow back later; reference still matches."""
    created = client.post(
        "/runs",
        json={"num_workers": 3, "worker_delay_seconds": {"worker-1": 0.3}},
    ).json()
    run_id = created["run_id"]

    result = {}
    thread = threading.Thread(
        target=lambda: result.update(
            resp=client.post(f"/runs/{run_id}/run_to_completion")
        )
    )
    thread.start()
    time.sleep(0.12)
    assert client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).status_code == 200
    time.sleep(0.12)
    assert client.get(f"/runs/{run_id}").status_code == 200
    assert client.post(f"/runs/{run_id}/workers", json={"num_workers": 3}).status_code == 200
    thread.join()

    final = result["resp"].json()
    assert final["finished"] is True
    assert final["verification"]["ok"] is True
    assert final["verification"]["steps_compared"] == 6
    assert final["committed_samples"] == 30
    assert len(final["history"]) == 6
