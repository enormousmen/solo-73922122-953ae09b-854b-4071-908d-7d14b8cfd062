"""FastAPI service for the elastic, batch-synchronous linear classifier drill."""

from __future__ import annotations

import itertools
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Annotated, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from . import dataset, reference
from .coordinator import (
    MAX_WORKERS,
    Run,
    resize_workers,
    set_hold,
    submit_report,
)
from .worker import Assignment, build_report

# Safety bound on auto-training rounds (a round never commits more than once);
# the fixed plan has far fewer batches, so this only guards against infinite loops.
MAX_AUTO_ROUNDS = 1000

app = FastAPI(
    title="Elastic Batch-Synchronous Linear Classifier",
    description=(
        "Training drill: fixed global sample order, whole-batch gradient "
        "updates, simulated workers that can be resized mid-batch, one report "
        "slice may be withheld, and late/stale reports are ignored."
    ),
    version="1.0.0",
)

_runs: Dict[str, Run] = {}
_runs_lock = threading.Lock()
_run_ids = itertools.count(1)


# --------------------------------------------------------------------------
# Request / response models
# --------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    num_workers: int = Field(default=MAX_WORKERS, ge=1, le=MAX_WORKERS)
    learning_rate: float = Field(default=0.5, gt=0.0, le=2.0)
    # Optional simulated gradient-compute delay per worker, e.g.
    # {"worker-2": 1.0} makes worker-2 slow.  The delay is spent without the
    # run lock held, so status/resize calls interleave with the computation.
    worker_delay_seconds: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_delays(self):
        for worker_id, delay in self.worker_delay_seconds.items():
            if worker_id not in {f"worker-{i}" for i in range(MAX_WORKERS)}:
                raise ValueError(
                    f"unknown worker {worker_id!r}; expected worker-0..worker-{MAX_WORKERS - 1}"
                )
            if not 0.0 <= float(delay) <= 60.0:
                raise ValueError(
                    f"worker_delay_seconds[{worker_id!r}] must be within [0, 60] seconds"
                )
        return self


class ResizeRequest(BaseModel):
    num_workers: int = Field(ge=1, le=MAX_WORKERS)


class HoldRequest(BaseModel):
    held: bool = True


class AssignRequest(BaseModel):
    worker_id: str
    batch_id: Optional[int] = None


class ReportRequest(BaseModel):
    batch_id: int
    shard_id: str
    worker_id: str
    attempt: int
    sample_indices: Annotated[List[int], Field(min_length=1)]
    sample_count: Annotated[int, Field(ge=1)]
    gradient: Annotated[List[float], Field(min_length=5, max_length=5)]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _get_run(run_id: str) -> Run:
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
    return run


def _roundtrip(run: Run) -> dict:
    """Simulated workers answer every outstanding lease for the current batch.

    The run lock is held only while snapshotting the leases and while each
    report is *submitted*.  Gradient computation (including any simulated slow
    worker delay) runs outside the lock, so operator calls such as
    ``GET /runs/{id}`` and ``POST /runs/{id}/workers`` keep being served while
    a worker is still computing its gradient.

    A held slice is not answered by the simulated workers: its result stays
    withheld until the hold is released, so the batch cannot commit.  A lease
    whose attempt was superseded by a resize is skipped, and a rejected (409)
    report is dropped as a late reply.
    """
    with run.lock:
        if run.finished:
            return {"rounds": 0, "attempted": 0, "accepted": 0, "stale": 0}
        snapshot = [
            (
                Assignment(
                    batch_id=run.batch_index,
                    shard_id=s.shard_id,
                    worker_id=s.worker_id,
                    attempt=s.attempt,
                    sample_indices=s.sample_indices,
                ),
                run.weights.copy(),
            )
            for s in run.shards
            if s.status == "assigned" and not s.held
        ]

    attempted = 0
    accepted = 0
    stale = 0

    def _compute(item):
        assignment, weights = item
        delay = run.worker_delay_seconds.get(assignment.worker_id, 0.0)
        if delay:
            time.sleep(delay)
        return assignment, build_report(assignment, weights)

    # Compute every slice in parallel; the slow worker no longer blocks the
    # coordinator (the lock is free) or the faster workers' submissions.
    if snapshot:
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(snapshot))) as pool:
            futures = [pool.submit(_compute, item) for item in snapshot]
            for future in as_completed(futures):
                assignment, payload = future.result()
                with run.lock:
                    shard = run.shard(assignment.shard_id)
                    # Resize/re-dispatch while we were computing: the lease is
                    # gone, so do not even send the late report.
                    if (
                        shard.status != "assigned"
                        or shard.attempt != assignment.attempt
                        or shard.worker_id != assignment.worker_id
                        or run.batch_index != assignment.batch_id
                    ):
                        stale += 1
                        continue
                attempted += 1
                try:
                    submit_report(run, payload)
                    accepted += 1
                except HTTPException as exc:
                    if exc.status_code != 409:
                        raise
                    stale += 1  # late reply from a superseded lease / batch
    return {
        "rounds": 1 if snapshot else 0,
        "attempted": attempted,
        "accepted": accepted,
        "stale": stale,
    }


@app.get("/health")
def health():
    return {"status": "ok", "max_workers": MAX_WORKERS}


@app.get("/dataset")
def get_dataset():
    return {
        "n_samples": dataset.N_SAMPLES,
        "feature_dim": dataset.FEATURES.shape[1],
        "classes": sorted({int(v) for v in dataset.LABELS}),
        "global_order": [
            {
                "index": i,
                "features": [float(v) for v in dataset.FEATURES[i]],
                "label": int(dataset.LABELS[i]),
            }
            for i in range(dataset.N_SAMPLES)
        ],
        "batches": [
            {
                "batch_id": b,
                "sample_indices": list(range(*dataset.BATCH_BOUNDARIES[b])),
                "shards": [
                    {
                        "shard_id": f"b{b}-s{k}",
                        "sample_indices": list(
                            range(dataset.BATCH_BOUNDARIES[b][0] + a,
                                  dataset.BATCH_BOUNDARIES[b][0] + b2)
                        ),
                    }
                    for k, (a, b2) in enumerate(dataset.BATCH_SHARDS[b])
                ],
            }
            for b in range(len(dataset.BATCH_BOUNDARIES))
        ],
    }


@app.get("/reference")
def get_reference(learning_rate: float = 0.5):
    if not 0.0 < learning_rate <= 2.0:
        raise HTTPException(status_code=422, detail="invalid learning_rate")
    return reference.reference_run(learning_rate)


@app.post("/runs", status_code=201)
def create_run(req: CreateRunRequest):
    with _runs_lock:
        run_id = f"run-{next(_run_ids):04d}-{uuid.uuid4().hex[:6]}"
        run = Run(
            run_id=run_id,
            num_workers=req.num_workers,
            learning_rate=req.learning_rate,
            worker_delay_seconds=dict(req.worker_delay_seconds),
        )
        run.prepare_batch(0)
        _runs[run_id] = run
    return run.public_state()


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        return run.public_state()


@app.post("/runs/{run_id}/assign")
def assign(run_id: str, req: AssignRequest):
    """Return the lease (shard, worker, attempt, sample indices) for a worker.

    Leases are created by the coordinator when a batch is prepared or resized;
    this endpoint simply hands them back so simulated workers know what to
    compute.  Submitting a lease with a stale attempt is rejected by /report.
    """
    run = _get_run(run_id)
    with run.lock:
        if run.finished:
            return {"finished": True, "assignment": None}
        wanted = run.batch_index if req.batch_id is None else req.batch_id
        if wanted != run.batch_index:
            raise HTTPException(status_code=409, detail="stale batch")
        leases = []
        for shard in run.shards:
            if shard.status != "assigned":
                continue
            if shard.worker_id != req.worker_id:
                continue
            leases.append(
                {
                    "batch_id": run.batch_index,
                    "shard_id": shard.shard_id,
                    "worker_id": shard.worker_id,
                    "attempt": shard.attempt,
                    "sample_indices": shard.sample_indices,
                    "weights": [float(v) for v in run.weights],
                }
            )
        return {"finished": False, "batch_id": run.batch_index, "assignments": leases}


@app.post("/runs/{run_id}/report")
def report(run_id: str, req: ReportRequest):
    run = _get_run(run_id)
    result = submit_report(
        run,
        {
            "batch_id": req.batch_id,
            "shard_id": req.shard_id,
            "worker_id": req.worker_id,
            "attempt": req.attempt,
            "sample_indices": req.sample_indices,
            "sample_count": req.sample_count,
            "gradient": req.gradient,
        },
    )
    with run.lock:
        if run.finished:
            run.verification = reference.verify(run)
        result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/hold/{shard_id}")
def hold(run_id: str, shard_id: str, req: HoldRequest = HoldRequest()):
    run = _get_run(run_id)
    result = set_hold(run, shard_id, req.held)
    with run.lock:
        result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/workers")
def resize(run_id: str, req: ResizeRequest):
    run = _get_run(run_id)
    result = resize_workers(run, req.num_workers)
    with run.lock:
        result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/step")
def step(run_id: str):
    """Run one simulated worker round-trip (both worker types).

    All currently leased slices are computed and reported; gradient
    computation happens without the run lock held.  Slices held back are not
    reported; a stale lease produces a 409 that is silently dropped, exactly
    like a late reply.
    """
    run = _get_run(run_id)
    summary = _roundtrip(run)
    with run.lock:
        if run.finished:
            run.verification = reference.verify(run)
        state = run.public_state()
    summary["state"] = state
    return summary


@app.post("/runs/{run_id}/run_to_completion")
def run_to_completion(run_id: str):
    """Drive the run to completion without pinning the run lock.

    Each round snapshots and reports the current leases while letting the lock
    go between operations, so an operator can query status, resize the pool,
    or hold/release a slice *while simulated workers are still computing
    gradients*.  A resize that invalidates outstanding leases simply leaves
    this request with no progress for that round; the re-dispatched leases are
    picked up on the next round, so the same auto request keeps advancing
    according to the currently valid dispatches.  A held slice keeps the run
    blocked and is reported back via ``blocked_by_hold`` (the original
    interface contract).  Every batch still commits at most once, atomically.
    """
    run = _get_run(run_id)
    rounds = 0
    stale_total = 0
    while rounds < MAX_AUTO_ROUNDS:
        with run.lock:
            if run.finished:
                break
            actionable = [
                s for s in run.shards if s.status == "assigned" and not s.held
            ]
        if not actionable:
            # Blocked: either a slice is withheld, or every outstanding slice
            # is already reported and only a hold release can commit the batch.
            break
        summary = _roundtrip(run)
        rounds += summary["rounds"]
        stale_total += summary["stale"]
    with run.lock:
        if run.finished:
            run.verification = reference.verify(run)
        state = run.public_state()
        blocked_by_hold = [s.shard_id for s in run.held_shards()]
    state["blocked_by_hold"] = blocked_by_hold
    state["auto_rounds"] = rounds
    state["late_reports_dropped"] = stale_total
    return state


@app.get("/runs/{run_id}/verify")
def verify_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        if not run.finished:
            raise HTTPException(status_code=409, detail="run not finished")
        run.verification = reference.verify(run)
        return run.verification
