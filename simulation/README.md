# RAG Simulation Load Baseline

This directory contains a self-contained local load-test harness for the real
API + RAG graph + Redis Stack stack. Normal runs use **no provider credentials**
and make **no external model calls**: a local HTTP mock stands in for the
Cloudflare Workers AI and OpenAI endpoints.

## Limitations

- The scenario drives a **fixed query set** from the fixture corpus, not a
  representative sample of arbitrary user traffic.
- Responses come from deterministic fixture data returned by a **mocked model**
  that reproduces the provider wire contract and configurable per-stage delays,
  but not model quality, variance, or real-provider failures.
- This is a load baseline, not a **quality benchmark**; it is not the
  live-provider benchmark in `test/run_benchmark.py`. It measures
  request throughput, status outcomes, and latency under mocked model timing.
- The API's `RATE_LIMIT_SHORT_MAX_REQUESTS` and
  `RATE_LIMIT_LONG_MAX_REQUESTS` values are deliberately raised in
  `simulation/docker-compose.yml` (to 5000 and 50000) so the load profile is
  never throttled by the portfolio defaults.

## Components

- `docker-compose.yml` — project `rag-resilience-simulation` with `redis-stack`
  (Redis Stack on host port 16379, named volume `redis-data`), `inference-mock`
  (built from `simulation/mock/Dockerfile`, host port 18081), and `api` (the
  production Dockerfile, host port 18080) with healthchecks and
  `service_healthy` dependencies. The API points `OPENAI_BASE_URL` and
  `CLOUDFLARE_API_BASE` at the mock with dummy credentials and selects
  `VECTOR_STORE_PROVIDER=redis_stack`.
- `fixtures/fixture_set.json` and `seed_corpus.py` — six fixture records with
  deterministic 384-dimension hashed embeddings seeded directly into Redis
  Stack. Each record's nearest chunk sits in the retrieval band that exercises
  the full thinker path.
- `mock/server.py` — stdlib `ThreadingHTTPServer` serving Cloudflare
  embedding/rerank envelopes plus OpenAI structured chat completions with
  per-stage delays and `/healthz`, `/__stats` counters. Streaming requests are
  rejected with HTTP 501.
- `k6/baseline.js` — one `constant-vus` scenario round-robining fixture queries
  against `POST /rag/chat`, checking status 200 and a non-empty answer, with
  thresholds `http_req_failed: rate==0` and `checks: rate==1`.
- `run_simulation.py` — one-command lifecycle entrypoint. It preflights
  `docker`, `docker compose`, and `k6`, builds/starts the stack, waits for
  Redis `PING`, seeds fixtures, waits for API and mock readiness, runs k6,
  writes artifacts, and always runs `docker compose down --volumes
  --remove-orphans` in `finally` (including on failure and interruption) unless
  `--keep` is passed. Images and build cache are preserved for reuse.
- `calibrate.py` — opt-in, low-volume live-provider calibration (default 3
  queries, cap 5). It refuses to run unless provider credentials are present and
  writes a measured delay profile the mock can consume unchanged.

## Running

From the repository root with a running Docker daemon and `k6` on `PATH`:

```bash
uv run python simulation/run_simulation.py
uv run python simulation/run_simulation.py --run-id smoke --vus 2 --duration 10s
```

Results land in `data/simulation_results/<run-id>/` (override with
`--results-dir`): `summary.json` (raw k6 summary), `report.md` (request count,
status outcomes, latency), `inference-mock-stats.json` (per-stage mock
counters), and `run.json` (run metadata, image id, seeded chunks, stage timings,
and delay profile). The directory is git-ignored.

Calibration is opt-in only and needs real `OPENAI_API_KEY`,
`CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_AUTH_TOKEN`:

```bash
uv run python simulation/calibrate.py --queries 3 --repeats 1 \
  --output data/simulation_results/delay_profile.json
uv run python simulation/run_simulation.py --delay-profile data/simulation_results/delay_profile.json
```
