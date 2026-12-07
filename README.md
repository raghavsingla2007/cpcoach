# CPCoach

A coach for Codeforces. Enter a handle and CPCoach syncs its public history. It then shows:

- where you solve and where you stall (tag × difficulty, against what the model expects at your level)
- per-tag skill estimates with error bars
- ten problems a day, ranked by a LightGBM LambdaRank model
- the rating change you would get at each finishing place in an upcoming round

The ranker is evaluated offline against simple baselines, with confidence intervals. The
results are reported as they came out, including where the model does **not** beat a
one-line baseline.

**Live:** [cpcoach-sand.vercel.app](https://cpcoach-sand.vercel.app) ·
[API health](https://cpcoach-api.onrender.com/api/v1/health) ·
[model card](https://cpcoach-sand.vercel.app/model) ·
[API docs](https://cpcoach-api.onrender.com/docs)

> The API runs on Render's free tier and sleeps after 15 minutes idle. The first request after
> that takes about a minute; the site shows "Waking up the server…" meanwhile.

| | |
|---|---|
| ![Dashboard with the tag × difficulty heatmap](docs/screenshots/dashboard.webp) | ![Today's ten problems](docs/screenshots/today.webp) |
| **Dashboard:** rating, tag × difficulty heatmap coloured by observed vs expected solve rate, upsolve list | **Today:** ten ranked problems with a difficulty label and the reasons for each pick |
| ![Per-tag skills](docs/screenshots/skills.webp) | ![Contest what-if table](docs/screenshots/contests.webp) |
| **Skills:** per-tag offset from your overall level, ±1 sd | **Contests:** finishing place → rating change for an upcoming round, with the break-even rank |
| ![Model card](docs/screenshots/model.webp) | ![Mobile view of Today](docs/screenshots/mobile-today.webp) |
| **Model card:** the evaluation, including the tie with the baseline | **Mobile** (390 px) |

More: [landing page](docs/screenshots/landing.webp).

## Results

All numbers come from the committed reports: [`ml/reports/eval.md`](ml/reports/eval.md),
[`skill.md`](ml/reports/skill.md) and [`rating_formula.md`](ml/reports/rating_formula.md).

**Data and protocol:**
- **Sample:** a stratified sample of **3,000** Codeforces users, drawn across seven rating
  bands from 57,721 eligible users.
- **Volume:** **4,873,137** submissions, plus **10,486,178** rating changes from 962 rated
  contests.
- **Crawl:** 12 h 37 min at ≤ 1 request per 2.1 s.
- **Splits:** time-based, relative to the crawl date, with a 14-day purge. The test split was
  evaluated **once**.
- **Confidence intervals:** 95%, from 1,000 bootstrap resamples of *users*. Differences are
  paired.

### Skill model: per-tag IRT vs rating-only Elo

The task is next-attempt prediction. Each user's attempts in the next 14 days are predicted
from their data before that point. The test period has 85,881 attempts from 2,092 users.

| Model | Log loss ↓ | AUC ↑ | Brier ↓ |
|---|---|---|---|
| **Per-tag IRT (shipped)** | **0.2606** [0.2489, 0.2721] | **0.7334** [0.7223, 0.7444] | **0.0622** [0.0593, 0.0650] |
| Global offset only (no per-tag) | 0.2634 [0.2517, 0.2752] | 0.7310 [0.7197, 0.7419] | 0.0624 [0.0594, 0.0652] |
| No recency weighting | 0.2690 [0.2572, 0.2810] | 0.7249 [0.7137, 0.7358] | 0.0658 [0.0626, 0.0689] |
| Rating-only Elo | 0.2894 [0.2758, 0.3028] | 0.7030 [0.6903, 0.7153] | 0.0660 [0.0625, 0.0692] |

- **Against Elo:** Δ log loss **−0.0289** [−0.0363, −0.0217] and Δ AUC **+0.0304**
  [+0.0222, +0.0394].
- **Against global-only:** the per-tag offsets add a small but clear gain, Δ log loss −0.0028
  [−0.0038, −0.0019].
- **Fit time:** a median of 1.0 ms per user.

### Ranker: LightGBM LambdaRank vs baselines

On the test split there are 3,915 queries from 1,648 users, with about 200 candidates per query.
A query is a (user, date) pair. Its positives are the problems the user chose and first solved
in the next 14 days.

| Method | NDCG@10 | Recall@10 |
|---|---|---|
| B1 popularity | 0.0045 [0.0032, 0.0060] | 0.0022 [0.0015, 0.0030] |
| B2 heuristic (weak tags × rating window; the fallback) | 0.0143 [0.0122, 0.0164] | 0.0089 [0.0073, 0.0105] |
| B3 contest recency: (1 + solves) / days since the contest | 0.0946 [0.0858, 0.1024] | 0.0524 [0.0470, 0.0576] |
| **LTR** (LightGBM, 64 features) | **0.0976** [0.0893, 0.1054] | **0.0549** [0.0490, 0.0600] |
| LTR without skill-model features | 0.0967 [0.0878, 0.1046] | 0.0540 [0.0483, 0.0593] |

| Paired difference | Δ NDCG@10 | Δ Recall@10 |
|---|---|---|
| **LTR − B3 (headline)** | **+0.0030 [−0.0002, +0.0062]** | +0.0024 [+0.0000, +0.0050] |
| LTR − B2 (shipping gate) | +0.0833 [+0.0754, +0.0912] | +0.0460 [+0.0405, +0.0512] |
| LTR − B1 | +0.0930 [+0.0846, +0.1010] | +0.0527 [+0.0468, +0.0580] |
| LTR − LTR without skill features | +0.0009 [−0.0016, +0.0033] | +0.0009 [−0.0008, +0.0027] |

What this means:

- **The ranker statistically ties a one-line baseline.** The CI for LTR − B3 includes zero. B3
  ranks problems from recent contests by how many people solve them per day.
- **It mostly learned contest recency.** Days since the problem's contest carries 47% of the
  model's total gain. People mainly practise problems from recent rounds.
- **The skill features add nothing detectable to the ranking.** LTR without them scores the
  same within the CI. The skill model is still useful on its own (table above), for the
  Skills page and the heatmap.
- **The shipping gate passed, but it is only a floor.** The gate is LTR > B2, because B2 is what
  ships otherwise. B2 is a weak baseline, so passing it shows little. B3 was added before the
  single test run, after validation showed how weak B2 was; the protocol is pre-declared in
  `eval.md`.
- **Candidate generation caps every method.** Only 36.6% of test queries have any positive
  among their candidates; candidate recall is 0.137. On those queries, LTR − B3 is still a tie:
  +0.0082 [−0.0006, +0.0167].

### Rating formula vs published rating changes

The rating formula reimplements Codeforces' published algorithm, plus one rule found
empirically: first-time participants are rated in a separate pool. It was checked against the
50 most recent rated contests.

| Participants | Changes | MAE (points) | Exact | Within ±2 |
|---|---:|---:|---:|---:|
| Established (≥ 6 rated contests) | 341,248 | **2.54** | 55.4% | 88.6% |
| New accounts (1–5 contests) | 137,257 | 3.04 | 56.4% | 89.5% |
| First rated contest | 52,825 | 2.78 | 53.5% | 90.2% |
| *Published algorithm, one pool (established)* | 341,248 | 11.10 | 3.5% | 14.2% |

The error is concentrated in a few rounds (per-contest table in the report). The what-if table
assumes the most recent comparable round's participants, finishing in rating order, so it is
labelled an estimate.

**Caveats:**
- The label is a proxy for productive practice, not causal rating gain.
- Popularity is estimated from the 3,000 sampled users only.
- The skill model is miscalibrated at the extremes; see the calibration table in `skill.md`.
- The online hit rate on the model card is small-n and descriptive.

The [model card](https://cpcoach-sand.vercel.app/model) lists every caveat.

## Architecture

```mermaid
flowchart LR
  U["Browser"] -->|"pages"| V["Next.js on Vercel Hobby"]
  U -->|"JSON over CORS (strict allowlist)"| A["FastAPI on Render free<br/>Docker, 512 MB, 1 worker"]
  A -->|"in-process limiter, ≤ 1 req / 2.1 s"| CF["Codeforces API"]
  A <-->|"asyncpg"| N[("Neon Postgres")]
  M[["Model bundle in the image<br/>ranker.txt, skill.json, feature_spec.json,<br/>problem_stats.npz, metadata.json"]] -.->|"loaded at startup"| A
  GH["GitHub Actions nightly (02:00 UTC)"] -->|"catalog + recently viewed handles"| CF
  GH -->|"precomputed daily lists"| N
  GH -->|"GET /health"| A
  CI["GitHub Actions ci → deploy-api"] -->|"alembic upgrade, deploy hook"| A
  subgraph OFF["Offline (laptop)"]
    CR["Resumable crawler, 3,000 users"] --> P[("Parquet snapshot")]
    P --> T["Skill model, baselines, LambdaRank, eval reports"]
    T -->|"gate: LTR beats B2"| E["make export-model"]
  end
  CR -->|"≤ 1 req / 2.1 s"| CF
  E -.->|"committed to apps/api/models"| M
```

- **One codebase for training and serving.** `packages/core` holds attempts, the skill model,
  features, candidates, baselines, the rating formula and the reasons. Both `ml/` and the API
  import it.
- **Parity and leakage tests.** A train/serve parity test checks that the offline path and the
  database-backed API path produce identical feature vectors. A point-in-time leakage test
  checks that features at time T don't change when later rows are added.
- **Codeforces access.** All Codeforces calls go through `packages/cf_client`: typed models,
  one rate limiter per process, and retries. The API runs exactly one uvicorn worker, so that
  limiter is global.
- **Sync on demand.** The first visit runs about 3 Codeforces calls synchronously. Later visits
  are incremental and debounced for 5 minutes, with a lock per handle.
- **Daily lists.** Each list is computed once per (handle, UTC day, model version, strategy),
  then served from Postgres.
- **Runtime constraints.** The API image doesn't import pandas, polars, pyarrow or duckdb. The
  model bundle loads with numpy and lightgbm only, to fit in 512 MB.

## System numbers

Measured on 2026-12-07.

| | |
|---|---|
| Memory, API container | 92 MiB idle, **254 MiB peak** (cgroup) after first-syncing handles with 11,228 and 8,604 submissions and serving every endpoint (production image, run locally in Docker). Limit: 512 MB. |
| Model bundle | 1.5 MB (LightGBM text model 1.4 MB); loads in 52 ms |
| Live API, warm, time to first byte | p50 / p95 over 20 requests on one connection, client-side, including about 45 ms of network:<br/>profile 187 / 261 ms · tag analytics 201 / 295 ms · skills 156 / 207 ms<br/>today's list (cached) 179 / 240 ms · model card 189 / 651 ms<br/>what-if 2.97 / 3.23 s (rating formula over a pool of ~9k, on Render's shared CPU; 0.15–0.18 s locally) |
| Sync | incremental sync of a 502-submission handle on the live API: 5.9 s (mostly the Codeforces limiter)<br/>first sync of an 11,228-submission handle: 17.0 s (local Docker) |
| Daily list, uncached | 0.16–0.18 s to compute (candidates, features, LightGBM, reasons; local Docker); cached reads take about 8 ms there |
| Cold start | Render free sleeps after 15 min idle; the first request then takes about a minute (Render's behaviour, not measured here) |
| Tests | 497 Python tests (cf_client 39 · core 149 · api 204 · ml 105) |

**Cost: ₹0/month, no card on any service**

| Item | Service | Cost |
|---|---|---|
| Frontend | Vercel Hobby | ₹0 |
| API | Render free web service (Docker, Singapore, 512 MB) | ₹0 |
| Database | Neon free tier | ₹0 |
| CI, deploys, nightly cron | GitHub Actions (public repo) | ₹0 |
| Domain | default subdomains | ₹0 |
| **Total** | | **₹0 / month** |

## Tech stack

- **API:**
  - Python 3.12, FastAPI, Pydantic v2
  - SQLAlchemy 2.0 async + asyncpg, Alembic
  - structlog, httpx
  - uv workspace with one lockfile
- **ML (offline):** pandas/Polars, DuckDB, scikit-learn, LightGBM (`lambdarank`), SciPy, typer.
  None of these except LightGBM are in the API image.
- **Web:**
  - Next.js 16 (App Router), TypeScript strict
  - Tailwind CSS v4, Recharts
  - TanStack Query
  - API types generated from the OpenAPI document (`openapi-typescript`)
- **Data:** Neon Postgres in production; Postgres 16 in Docker locally.
- **Hosting:** Vercel Hobby (web), Render free (API, Docker), GitHub Actions (CI, deploys,
  nightly job).

```
apps/api/            FastAPI: routers → services → repositories → db; jobs/nightly.py; models/ (committed bundle)
apps/web/            Next.js app; src/lib/api/ holds generated types only
packages/cf_client/  the only way to call Codeforces
packages/core/       logic shared by training and serving
ml/                  crawl → dataset → train → evaluate → export; reports/ (committed)
docs/                PLAN.md, screenshots/
```

## Run locally

Requirements:
- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 from `.python-version`
- Node 24 with pnpm 12.26.0 (`corepack enable` picks it up from `apps/web/package.json`)
- Docker

```bash
cp .env.example .env        # DATABASE_URL=postgresql+asyncpg://cpcoach:cpcoach@localhost:5432/cpcoach
make setup                  # uv sync + pnpm install
make db-up                  # Postgres 16 in Docker (docker-compose.yml)
make migrate                # alembic upgrade head
make api                    # http://localhost:8000 (docs at /docs), 1 worker, reload

cp apps/web/.env.example apps/web/.env.local   # NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
make web                    # http://localhost:3000
```

The API calls the real Codeforces API at ≤ 1 request per 2.1 s. The model bundle in
`apps/api/models/` is committed, so recommendations work without training anything. `make help`
lists every target.

**Reproduce the ML** (about 13 h of crawling; run it under `caffeinate -i` on macOS):

```bash
make crawl && make dataset           # raw JSONL.gz → validated Parquet snapshot (ml/data/, gitignored)
make skill-eval                      # tune + evaluate the skill model → ml/reports/skill.md
make queries && make train           # ranking queries, LightGBM tuned on validation only
make eval                            # the single test evaluation → ml/reports/eval.md
make export-model                    # refuses to export unless the gate passes
make rating-eval                     # → ml/reports/rating_formula.md
```

## Testing, CI and deploys

- **Tests**:
  - **cf_client:** respx with recorded fixtures; tests never call the real Codeforces API.
  - **core:** skill-model parameter recovery, the point-in-time leakage test, the train/serve
    parity test, and the rating formula against a real contest.
  - **api:** sync, endpoint contracts and the nightly job, against Postgres.
  - **ml:** metrics checked against `sklearn.metrics.ndcg_score`, plus an end-to-end
    tiny-pipeline smoke test.
  - **web:** ESLint, `tsc --noEmit` and `next build`.
- **`ci.yml`** runs on every push and PR:
  - **Python:** ruff, ruff format, mypy (strict for `packages/*`) and pytest against a
    `postgres:16` service.
  - **Web:** lint, typecheck and build.
  - **OpenAPI drift:** the regenerated TypeScript types must match the committed ones.
- **`deploy-api.yml`** runs after CI passes on `main`:
  1. Run `alembic upgrade head` on Neon.
  2. Call the Render deploy hook (Render auto-deploy is off).
  3. Poll `/api/v1/health` until `git_sha` equals the pushed commit.

  Rollback is `git revert`.
- **`nightly.yml`** runs at 02:00 UTC:
  1. Refresh the problem and contest catalog.
  2. Re-sync handles viewed in the last 7 days.
  3. Precompute today's lists.
  4. Ping `/health`.

  It runs within a 40-minute budget and logs no secrets.
- **Vercel** builds `apps/web` from `main`. `apps/web/vercel.json` pins pnpm 12.26.0.

## Future work

These were deliberately left out of the 4-day, ₹0 scope (from [`docs/PLAN.md`](docs/PLAN.md) §13):

- **ML:**
  - online evaluation (team-draft interleaving / A/B) and impression logging
  - diversity re-ranking (MMR) and uncertainty-driven exploration
  - co-solve embeddings
  - a zone-of-proximal-development baseline (P ≈ 0.5)
  - a quantile contest-delta model and "solve k problems" scenarios
  - post-contest analysis
  - a diagnostic set for brand-new users
  - Optuna tuning and scheduled retraining
- **Infra:**
  - Redis and background workers / priority queues
  - a dedicated VM
  - object storage
  - a custom domain
  - nightly `pg_dump` backups
  - hot-reloading model registry
- **Accounts:** GitHub OAuth, Codeforces handle verification, preferences and account deletion.
- **Observability:** Sentry, Prometheus/Grafana and alerts, an uptime monitor, k6 load tests and
  product analytics.
- **Product:** LeetCode integration, email digests, and LLM explanations of wrong submissions.
- **Testing:** Playwright end-to-end tests and Vitest component tests.

## License

[MIT](LICENSE). Data comes from the public [Codeforces API](https://codeforces.com/apiHelp).
Not affiliated with Codeforces.
