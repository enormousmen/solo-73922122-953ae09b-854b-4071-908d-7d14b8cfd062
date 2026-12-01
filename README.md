# Elastic Batch-Synchronous Linear Classifier (local drill)

A FastAPI + NumPy training drill for a **batch-synchronous elastic** linear
classifier. It reproduces the scenario where a worker node is temporarily
reclaimed: the job keeps going, workers can be resized mid-batch, one result
slice can be withheld, and late/stale worker reports are ignored. Final
weights and per-step sample progress match a single-worker reference run.

## How it works

- **Built-in labelled data** – `app/dataset.py` holds 30 hard-coded samples
  (4 features, 2 classes, labels alternating). No randomness at runtime, so
  the global sample order is identical everywhere.
- **Fixed batch plan** – the global order is cut into 6 contiguous batches
  (4/5/4/5/5/7 samples). Each batch is split into 3 contiguous record slices
  (shards). A batch advances only when **all** of its slices have an accepted
  report; weights and sample progress are updated together in one atomic
  commit.
- **Workers** – 1–3 simulated workers, identified as `worker-0..2`. Every
  non-reported slice is leased to one worker with an `attempt` (lease
  generation) number. Gradients are computed per slice with mean
  cross-entropy loss; the coordinator combines slice gradients weighted by
  sample count, which is exactly the full-batch gradient (up to float
  summation order).
- **Resize mid-batch** – `POST /runs/{id}/workers` changes the pool without
  waiting for old workers. Unreported slices are re-leased to the new pool
  and the attempt is bumped, so a late report from an old lease is rejected
  as `stale_report` and never counted. Already-committed samples are never
  recomputed.
- **Auto-training never blocks the API** – `POST /runs/{id}/run_to_completion`
  holds the run lock only for short state transitions (lease snapshots and
  report submissions). Gradient computation, including a simulated slow
  worker, runs *without* the lock, so the operator can still `GET` the run's
  status, resize the pool, or hold/release a slice while gradients are being
  computed. A resize therefore takes effect at the current batch boundary;
  the same auto request then continues on the re-dispatched leases. Late
  gradients from invalidated dispatches are dropped (`late_reports_dropped`
  in the response) and never participate in an update.
- **Withhold one slice** – `POST /runs/{id}/hold/{shard}` keeps at most one
  slice's result held. The batch cannot commit until it is released with
  `held=false`; then the whole batch commits in one step.
- **Verification** – `app/reference.py` replays the fixed order in a single
  worker with the same shards. `GET /runs/{id}/verify` compares every
  committed step's sample set and progress plus per-step/final weights
  (tolerance `1e-9`).

See the module docstrings in `app/coordinator.py` and `app/main.py` for details.

## Run with Docker Compose

```bash
docker compose up --build
# service `coordinator` listens on http://localhost:8000
# service `drill` runs the end-to-end scenario and exits 0 if verification passes
```

`drill` waits for the coordinator healthcheck, then drives: hold a slice, resize
3→1 workers, replay two late stale reports, release the slice, resize back to 3,
finish, and verify.

### Slow-worker + shrink concurrency demo

A second, profile-gated service reproduces the exact operational scenario: one
simulated worker computes its gradient slowly, and the operator shrinks the
pool 3→1 and queries the job *while that gradient is still being computed*.

```bash
docker compose --profile demo up --build
# or, against an already-running coordinator:
docker compose run --rm demo
```

The demo asserts (and prints each step) that:

- `GET /runs/{id}` and `POST /runs/{id}/workers` answer immediately while the
  slow worker is computing;
- the shrink re-leases outstanding slices at a bumped attempt while gradients
  already accepted for the current batch stay valid;
- the slow worker's late gradient is dropped (`409 stale_report` when replayed
  explicitly) and never enters an update;
- the original auto request keeps advancing on the valid dispatches and every
  batch commits exactly once;
- a withheld slice keeps blocking auto-training and comes back in
  `blocked_by_hold`, then the blocked batch commits once after release;
- the final per-batch sample sets and weights pass `GET /runs/{id}/verify`.

The same script runs locally:

```bash
python -m demo.slow_worker_resize_demo --base-url http://127.0.0.1:8000
```

A simulated slow worker is configured at run creation with
`worker_delay_seconds`, e.g. `{"worker-2": 1.0}`. The delay is spent outside
the run lock, which is what makes the concurrent calls possible.

## Run locally (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest
uvicorn app.main:app --port 8000
python -m app.drill_client --base-url http://127.0.0.1:8000
pytest -q
```

## API examples

```bash
# 1. create a run with 3 workers (optionally simulate a slow worker)
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"num_workers": 3, "learning_rate": 0.5,
       "worker_delay_seconds": {"worker-2": 1.0}}'

# 2. a simulated worker asks for its leases (returns shard id + attempt + weights)
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' -d '{"worker_id": "worker-1"}'

# 3. worker reports its slice gradient back (count-weighted, mean BCE gradient)
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s1", "worker_id": "worker-1", "attempt": 1,
    "sample_indices": [1, 2], "sample_count": 2,
    "gradient": [0.0, -0.9242, -0.48745, 0.53685, -0.0576]
  }'

# 4. withhold one slice result for the current batch
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": true}'

# 5. release it -> batch commits atomically
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": false}'

# 6. resize workers mid-batch (old leases become stale)
curl -s -X POST localhost:8000/runs/<run_id>/workers \
  -H 'content-type: application/json' -d '{"num_workers": 1}'

# 7. finish, inspect, and verify against the single-worker reference
curl -s -X POST localhost:8000/runs/<run_id>/run_to_completion
curl -s localhost:8000/runs/<run_id>
curl -s localhost:8000/runs/<run_id>/verify
```

Other endpoints: `GET /health`, `GET /dataset`, `GET /reference?learning_rate=0.5`,
`POST /runs/{id}/step` (one worker round-trip).

## Verified behaviour

- `pytest -q` → 38 passed:
  - the original 28 in-process tests (reference equality for 1/2/3 initial
    workers, resize-down/up, hold/release, duplicate and wrong-gradient
    rejection, concurrent reports committing once, 10 seeded random
    resize/hold/stale-replay interleavings, combined scenarios);
  - 6 in-process tests for the lock-free auto driver (delay validation,
    "run lock is free while a slow worker computes", `/step` summary,
    reference equality with a delayed worker);
  - 4 tests that boot real uvicorn and issue concurrent HTTP requests: status
    query and 3→1 resize answered immediately during slow-worker computation,
    stale late-gradient rejection (409), hold blocking via `blocked_by_hold`,
    and shrink-then-grow-back reference equality.
- Live drill against uvicorn: 3 workers → hold `b0-s1` → 1 worker with two
  stale 409s → release → finish (`committed_samples=30`,
  `max_abs_weight_diff=0.0` for default LR; tolerance `1e-9`).
- Live concurrency demo (`demo/slow_worker_resize_demo.py`) against uvicorn:
  concurrent GET/resize during a 1 s slow-worker compute return in single-digit
  milliseconds, the late gradient is dropped, the auto request finishes all six
  batches with one commit each, and verification reports `ok=true`.

## Known gaps / notes

- Simulated workers are in-process/HTTP clients (`app/drill_client.py`,
  `app/main.py::_roundtrip`); there is no separate worker service or queue.
  The lease/attempt protocol is the part that models reclamation.
- A slice is held by clamping it (`held`); the coordinator still accepts and
  stages a report for it if one arrives, but the batch commit is blocked until
  the hold is released. Only one slice may be held at a time. The simulated
  auto driver never answers a held slice, so after a hold blocks
  `run_to_completion`, releasing it and calling the endpoint again commits the
  batch (a manually reported held slice can still commit immediately on
  release).
- Run state is in memory: a coordinator restart drops runs; no persistence,
  no authentication, no rate limiting (local drill only).
- `num_workers` is capped at 3 (`MAX_WORKERS`); the API returns 422 beyond it.
  `worker_delay_seconds` accepts `worker-0..2` with values in `[0, 60]`.
- Docker/Compose files are included and the Compose YAML is validated, but
  this sandbox has no Docker daemon, so `docker compose build/up` was not
  executed here. The identical image contents (FastAPI app + demo package)
  were exercised under uvicorn locally, including the demo profile's command
  (`python -m demo.slow_worker_resize_demo`).
- The HTTP test suite launches a uvicorn subprocess on an ephemeral port. Its
  teardown uses graceful stdin close followed by terminate/kill; sandboxes that
  forbid signalling child processes may leave that one test server behind
  (each run still gets a fresh random port).
- Verification uses strict `1e-9` on weights; the theoretical float difference
  from summation order is far below that.
