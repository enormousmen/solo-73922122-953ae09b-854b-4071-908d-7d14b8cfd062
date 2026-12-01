"""API demo: slow simulated worker + mid-batch shrink while auto-training runs.

Scenarios demonstrated against the live coordinator over plain HTTP:

1. A run is created with 3 simulated workers; worker-2 is deliberately slow
   (its gradient computation sleeps).
2. ``POST /runs/{id}/run_to_completion`` is started in a background thread.
   While worker-2 is *still computing*, the operator:
     - GETs the same run's status (must answer immediately), and
     - shrinks the pool 3 -> 1 (must answer immediately and take effect on the
       current batch, not after the whole round).
   The slow worker's late gradient on its invalidated dispatch is dropped and
   never participates in an update; the same auto request continues on the
   valid re-dispatched leases and finishes the job.
3. A second run proves that a late report for an invalidated lease is rejected
   with HTTP 409 ``stale_report``.
4. A third run shows that a withheld slice keeps blocking auto-training and the
   blocked shard is returned via the original ``blocked_by_hold`` field; after
   release the batch commits exactly once.

Every run ends with the built-in single-worker reference check
(``GET /runs/{id}/verify``), comparing per-batch sample sets and weights.

Usage:
    python -m demo.slow_worker_resize_demo --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys
import threading
import time

import httpx
import numpy as np

from app.dataset import DATASET
from app.model import slice_gradient

SLOW_SECONDS = 1.0


class DemoFailure(AssertionError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise DemoFailure(message)
    print(f"    ✓ {message}")


def _gradient_payload(lease: dict) -> dict:
    idx = lease["sample_indices"]
    weights = np.asarray(lease["weights"], dtype=np.float64)
    gradient = slice_gradient(weights, DATASET[idx, :4], DATASET[idx, 4])
    return {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": lease["worker_id"],
        "attempt": lease["attempt"],
        "sample_indices": idx,
        "sample_count": len(idx),
        "gradient": [float(v) for v in gradient],
    }


def scenario_concurrent_resize(client: httpx.Client) -> None:
    print("\n[1/3] Auto-training with a slow worker; resize while it computes")
    created = client.post(
        "/runs",
        json={
            "num_workers": 3,
            "worker_delay_seconds": {"worker-2": SLOW_SECONDS},
        },
    ).json()
    run_id = created["run_id"]
    t0 = time.monotonic()

    def stamp(message: str) -> None:
        print(f"  [+{time.monotonic() - t0:5.2f}s] {message}")

    stamp(f"created {run_id} with 3 workers (worker-2 slow={SLOW_SECONDS}s)")

    outcome: dict = {}

    def auto_train() -> None:
        resp = client.post(f"/runs/{run_id}/run_to_completion", timeout=60.0)
        outcome["resp"] = resp

    thread = threading.Thread(target=auto_train, name="auto-train")
    thread.start()
    stamp("POST /run_to_completion started in background")

    # Give the auto driver time to enter its first compute round; worker-2 is
    # now sleeping inside gradient computation, holding no coordinator lock.
    time.sleep(SLOW_SECONDS * 0.4)

    get_started = time.monotonic()
    state = client.get(f"/runs/{run_id}")
    get_latency = time.monotonic() - get_started
    get_body = state.json()
    stamp(
        f"GET /runs/{run_id} while gradients are in flight -> {state.status_code} "
        f"in {get_latency * 1000:.0f} ms (batch={get_body['current_batch']}, "
        f"committed={get_body['committed_samples']}, workers={get_body['num_workers']})"
    )
    _check(state.status_code == 200, "status query answered while a worker is computing")
    _check(get_latency < SLOW_SECONDS / 2, "status query was not blocked behind training")

    resize_started = time.monotonic()
    resize = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1})
    resize_latency = time.monotonic() - resize_started
    body = resize.json()
    stamp(
        f"POST /workers {{num_workers: 1}} -> {resize.status_code} in "
        f"{resize_latency * 1000:.0f} ms, removed={body['removed_workers']}"
    )
    for shard in body["shards"]:
        stamp(
            f"    {shard['shard_id']}: status={shard['status']} "
            f"worker={shard['worker_id']} attempt={shard['attempt']} held={shard['held']}"
        )
    _check(resize.status_code == 200, "shrink accepted while the slow worker is computing")
    _check(resize_latency < SLOW_SECONDS / 2, "shrink took effect immediately (no full-round wait)")
    reported_before = [s for s in body["shards"] if s["status"] == "reported"]
    re_leased = [s for s in body["shards"] if s["status"] == "assigned"]
    _check(len(reported_before) >= 1, "already accepted gradients of this batch stay valid")
    _check(
        all(s["worker_id"] == "worker-0" and s["attempt"] == 2 for s in re_leased),
        "unreported slices re-leased to worker-0 at a new attempt",
    )

    # Status must stay readable right after the resize as well.
    again = client.get(f"/runs/{run_id}")
    _check(again.status_code == 200 and again.json()["num_workers"] == 1,
           "run status reflects the new single-worker pool")

    thread.join()
    elapsed = time.monotonic() - t0
    resp = outcome["resp"]
    final = resp.json()
    stamp(
        f"auto request returned -> http={resp.status_code} finished={final['finished']} "
        f"samples={final['committed_samples']} rounds={final.get('auto_rounds')} "
        f"late_dropped={final.get('late_reports_dropped')}"
    )
    _check(resp.status_code == 200 and final["finished"] is True, "run reached completion")
    _check(final["committed_samples"] == 30, "all 30 samples committed exactly once each")
    _check(final.get("late_reports_dropped", 0) >= 1, "slow worker's late gradient was dropped")
    _check(len(final["history"]) == 6, "each of the 6 batches committed exactly once")
    _check(elapsed < SLOW_SECONDS * 6,
           "auto request kept advancing instead of serialising behind the slow worker")

    verify = client.get(f"/runs/{run_id}/verify").json()
    stamp(
        f"GET /verify -> ok={verify['ok']} steps={verify['steps_compared']} "
        f"max_abs_weight_diff={verify['max_abs_weight_diff']:.3e}"
    )
    _check(verify["ok"] is True, "per-batch samples and weights match the single-worker reference")
    _check(verify["max_abs_weight_diff"] <= verify["tolerance"], "weight diff within 1e-9 tolerance")


def scenario_stale_report_rejected(client: httpx.Client) -> None:
    print("\n[2/3] Late gradient for an invalidated dispatch is rejected (409)")
    created = client.post("/runs", json={"num_workers": 3}).json()
    run_id = created["run_id"]
    print(f"  created {run_id} with 3 workers")

    leases = client.post(
        f"/runs/{run_id}/assign", json={"worker_id": "worker-2"}
    ).json()["assignments"]
    old_lease = leases[0]
    payload = _gradient_payload(old_lease)
    print(f"  worker-2 captured lease {old_lease['shard_id']} attempt={old_lease['attempt']}")

    resize = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).json()
    new_lease = next(
        s for s in resize["shards"] if s["shard_id"] == old_lease["shard_id"]
    )
    print(
        f"  resize 3->1: {old_lease['shard_id']} re-leased to "
        f"{new_lease['worker_id']} attempt={new_lease['attempt']}"
    )
    _check(
        (new_lease["worker_id"], new_lease["attempt"])
        != (old_lease["worker_id"], old_lease["attempt"]),
        "the slow worker's dispatch was fenced off",
    )

    late = client.post(f"/runs/{run_id}/report", json=payload)
    detail = late.json().get("detail")
    print(f"  late report on the old attempt -> HTTP {late.status_code} detail={detail}")
    _check(late.status_code == 409, "late gradient rejected with 409")
    _check(
        isinstance(detail, dict) and detail.get("reason") == "stale_report",
        "rejection reason is stale_report",
    )

    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    verify = client.get(f"/runs/{run_id}/verify").json()
    print(
        f"  run finished: samples={final['committed_samples']} "
        f"stale_counter={final['counters']['stale_reports']} verify_ok={verify['ok']}"
    )
    _check(final["counters"]["stale_reports"] >= 1, "stale report counted, never applied")
    _check(verify["ok"] is True, "weights still match the reference after dropping the late report")
    _check(len(final["history"]) == 6, "still exactly one commit per batch")


def scenario_hold_blocks(client: httpx.Client) -> None:
    print("\n[3/3] Withheld slice blocks auto-training and is reported back")
    created = client.post("/runs", json={"num_workers": 3}).json()
    run_id = created["run_id"]
    held = "b0-s1"
    print(f"  created {run_id}; withholding {held}")
    hold_resp = client.post(f"/runs/{run_id}/hold/{held}", json={"held": True})
    _check(hold_resp.status_code == 200, "hold accepted")

    blocked = client.post(f"/runs/{run_id}/run_to_completion").json()
    print(
        f"  run_to_completion returned: finished={blocked['finished']} "
        f"committed={blocked['committed_samples']} blocked_by_hold={blocked['blocked_by_hold']}"
    )
    _check(blocked["finished"] is False, "auto-training stops without committing while held")
    _check(blocked["blocked_by_hold"] == [held], "blocked shard returned via blocked_by_hold")

    release = client.post(f"/runs/{run_id}/hold/{held}", json={"held": False})
    _check(release.status_code == 200, "hold released")
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    verify = client.get(f"/runs/{run_id}/verify").json()
    print(
        f"  after release: finished={final['finished']} samples={final['committed_samples']} "
        f"batches_committed={len(final['history'])} verify_ok={verify['ok']}"
    )
    _check(final["finished"] is True and final["committed_samples"] == 30, "run completes after release")
    _check(
        final["history"][0]["sample_indices"] == [0, 1, 2, 3] and len(final["history"]) == 6,
        "the blocked batch committed once with its full sample set",
    )
    _check(verify["ok"] is True, "reference verification passes")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        health = client.get("/health")
        health.raise_for_status()
        print(f"coordinator at {args.base_url} is healthy: {health.json()}")
        try:
            scenario_concurrent_resize(client)
            scenario_stale_report_rejected(client)
            scenario_hold_blocks(client)
        except DemoFailure as exc:
            print(f"\nDEMO FAILED: {exc}", file=sys.stderr)
            return 1
    print("\nALL DEMO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
