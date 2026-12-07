# CPCoach — Project Plan (4-day, ₹0 edition)

CPCoach is a personalized competitive-programming coach for Codeforces. Enter a handle and the app syncs that user's full submission history. It then shows:

- tag × difficulty analytics,
- per-tag skill estimates (IRT with shrinkage),
- a daily ranked problem list from a LightGBM LambdaRank model, evaluated offline against popularity and heuristic baselines,
- a "what-if rank → rating delta" table for upcoming contests, built on a Codeforces rating-formula implementation validated against real rating changes.

**Hard constraints**
- 4 days of build time.
- ₹0: only free tiers that need no credit card, no paid APIs, no custom domain.
- No auth.
- Public repo, MIT license.
- Python 3.12, Node 24 LTS, Neon Postgres.
- The user makes every git commit.

---

## 1. Architecture

### Components
| Component | Where | Role |
|---|---|---|
| **web** | Next.js on Vercel Hobby | Static/landing pages. Data is fetched **client-side, directly from the API** (CORS), so slow syncs never hit Vercel function timeouts. |
| **api** | FastAPI in Docker on a **Render free web service** (Docker runtime, Singapore region, 512 MB RAM) | REST `/api/v1`. On-demand synchronous sync. Analytics, skills, recommendations, what-if. Loads the model bundle at startup. Runs with exactly **1 uvicorn worker**, which keeps the in-process rate limiter global. |
| **Neon Postgres** | Neon free tier | System of record: catalog, handles, submissions, attempts, skills, recommendation lists. |
| **nightly job** | GitHub Actions cron (public repo, free) | Refreshes the catalog, re-syncs handles viewed in the last 7 days, precomputes today's recommendations, and pings `/health`. Runs the **same Python code** as the API, connecting directly to Neon. |
| **offline ML** | Laptop | Crawls about 3k users, builds a Parquet snapshot, trains the skill model and ranker, evaluates them, and exports a **model bundle that is committed** to `apps/api/models/` and shipped inside the image. |
| **packages/core** | Shared Python package | Attempts, skill model, features, candidates, baselines and rating formula. Imported by **both** `ml/` and `apps/api`, which gives train/serve parity. |
| **packages/cf_client** | Shared Python package | Typed async Codeforces client: pydantic models, one async rate limiter (1 req / 2.1 s), retries with backoff. |

### Why Render (free web service)
Hugging Face Spaces was the original choice, but Docker (and Gradio) Spaces now require a paid PRO plan, which breaks the ₹0 / no-card constraint. Render's free web service, the documented fallback, is now the API host.

| | Render free web service (Docker runtime, Singapore) |
|---|---|
| RAM | **512 MB**. The API runtime must **not import pandas, polars, pyarrow or duckdb**, and the model bundle must load with **numpy + lightgbm only** (§5.7). |
| Workers | Exactly **1 uvicorn worker** (the CF limiter is per process). |
| Sleep | After **15 min** idle, with a **~1 min cold start**. The web app shows a **"Waking up the server…"** state (§7). The nightly cron does **not** keep it warm. |
| Port / version | Listens on Render's **`PORT`** env var. `GIT_SHA` falls back to Render's **`RENDER_GIT_COMMIT`** at runtime. |
| Card needed | No (but see the risk below) |
| Deploy | Render auto-deploy **off**. `deploy-api.yml` calls a Render **deploy hook** (GitHub secret `RENDER_DEPLOY_HOOK_URL`) and polls `/api/v1/health` until `git_sha` matches (§8). |

**Risks:** Codeforces or Cloudflare may throttle datacenter egress; this is checked on **Day 1–2** by deploying early. Render may ask some accounts for card verification; if it does, **re-evaluate the host** rather than add a card. Limits should be re-verified when signing up.

### Diagram
```mermaid
flowchart LR
  U["Browser"] -->|"pages"| V["Next.js on Vercel Hobby"]
  U -->|"fetch JSON (strict CORS allowlist)"| A["FastAPI on Render free (Docker, 512 MB, 1 worker)"]
  A -->|"in-process limiter, ≤ 1 req / 2.1 s"| CF["Codeforces API"]
  A <-->|"asyncpg"| N[("Neon Postgres")]
  M[["Model bundle baked into image: ranker.txt, skill.json, feature_spec.json, metadata.json, problem_stats.npz"]] -.->|"loaded at startup"| A
  GH["GitHub Actions nightly cron"] -->|"catalog + recent handles"| CF
  GH --> N
  GH -->|"GET /health (smoke check, not keep-warm)"| A
  D["GitHub Actions deploy-api.yml"] -->|"deploy hook"| R["Render (auto-deploy off)"]
  R -->|"build + deploy image"| A
  D -->|"poll /api/v1/health until git_sha matches"| A
  A -.->|"stretch, optional"| L["Groq / Gemini free tier"]
  subgraph OFF["Offline on laptop"]
    CR["Resumable crawler, ~3k users"] -->|"≤ 1 req / 2.1 s"| CF
    CR --> P[("raw JSONL.gz → Parquet snapshot")]
    P --> T["Skill model + baselines + LambdaRank + eval report"]
    T -->|"passes gate"| E["export → apps/api/models (committed)"]
  end
  E -.-> M
```

### Key flows
1. **First visit to `/u/{h}`.** The web app calls `GET /handles/{h}`. If the handle is unknown or stale (more than 1 h), the web app calls `POST /handles/{h}/sync`, which runs **synchronously**:
   - `user.info` validates the handle (404 if it doesn't exist).
   - `user.status` returns all submissions in one call for a first sync. Later syncs page `count=200` until they reach the watermark.
   - `user.rating` returns rating history.

   The API then upserts, recomputes attempts, refits skills, and invalidates today's recommendation list. That is about 3 CF calls, roughly 7–15 s. The UI shows a "Syncing from Codeforces…" state. If the Render instance was asleep, the first request takes ~1 min and the UI shows "Waking up the server…" first.
2. **Debounce.** If `last_synced_at` is under 5 min old, sync returns the cached result without calling CF. A per-handle `asyncio.Lock` coalesces concurrent syncs of the same handle.
3. **Recommendations.** `GET /handles/{h}/recommendations` returns the stored list for `(handle, UTC date, model_version, strategy)` if one exists. Otherwise it generates candidates, builds features with `core`, runs `booster.predict`, attaches reasons, and stores the result. Later syncs mark `solved_at` on items, which gives a small online hit-rate metric.
4. **Nightly (02:00 UTC, GitHub Actions).** `uv run python -m cpcoach_api.jobs.nightly` refreshes `problemset.problems` and `contest.list`, incrementally syncs handles viewed in the last 7 days, precomputes their lists, and pings `/health` as a smoke check (this does not keep the free Render instance warm).
5. **Model update.** Retrain on the laptop, run `make export-model` (gated), commit the bundle, merge to main, and `deploy-api.yml` triggers the Render deploy hook, which rebuilds and redeploys the image. **Rollback is `git revert`.**

---

## 2. Folder structure
```
cpcoach/
├── apps/
│   ├── api/
│   │   ├── src/cpcoach_api/
│   │   │   ├── main.py  config.py  deps.py  logging.py  ratelimit.py
│   │   │   ├── routers/        # health, handles, analytics, skills, recommendations, contests, model
│   │   │   ├── schemas/        # Pydantic response models
│   │   │   ├── services/       # sync, analytics, skills, recommender, whatif
│   │   │   ├── repositories/   # SQL access
│   │   │   ├── db/             # SQLAlchemy models, session
│   │   │   ├── ml_runtime/     # bundle loader + feature_spec check
│   │   │   └── jobs/nightly.py
│   │   ├── migrations/         # Alembic
│   │   ├── models/             # COMMITTED model bundle (few MB)
│   │   ├── tests/{unit,integration,fixtures/cf}/
│   │   ├── Dockerfile  pyproject.toml   # image built from the repo root (render.yaml)
│   └── web/
│       ├── src/app/            # /, /u/[handle], /u/[handle]/today, /u/[handle]/skills, /u/[handle]/contests, /model
│       ├── src/components/{charts,reco,contest,ui}/
│       ├── src/lib/api/        # openapi-typescript generated types + fetch wrapper
│       └── package.json
├── packages/
│   ├── cf_client/              # client.py, models.py, limiter.py, errors.py
│   └── core/                   # attempts.py, skill.py, candidates.py, baselines.py, features.py, rating.py, reasons.py
├── ml/
│   ├── src/cpcoach_ml/{crawl,dataset,train,evaluate,export}/   # metrics live in evaluate/
│   ├── configs/default.yaml
│   ├── reports/                # COMMITTED: eval.md, skill.md, rating_formula.md, figures/
│   ├── data/                   # gitignored: raw/, snapshots/
│   └── tests/
├── docs/  PLAN.md  screenshots/
├── .github/workflows/  ci.yml  deploy-api.yml  nightly.yml
├── docker-compose.yml          # local Postgres only
├── render.yaml  .dockerignore  # Render blueprint (free, Docker, Singapore, autoDeploy off)
├── pyproject.toml  uv.lock  Makefile  .env.example  LICENSE  README.md  CLAUDE.md
```

---

## 3. Data model (Neon Postgres, trimmed)
There are no users, sessions, verification, job or model-registry tables. Model metadata comes from the shipped `metadata.json`.

| Table | Key fields | Notes |
|---|---|---|
| `contests` | id (CF), name, division (parsed from name), phase, start_time, duration_s, is_rated | `contest.list` |
| `problems` | id, contest_id, index, name, rating NULL, solved_count, unique(contest_id, index) | `problemset.problems` |
| `problem_tags` | problem_id, tag; PK both | index on tag |
| `cf_handles` | id, handle (citext unique), rating, max_rating, rank, contest_count, last_submission_id (watermark), last_synced_at, last_viewed_at, created_at | `last_viewed_at` drives the nightly refresh |
| `submissions` | id (CF), handle_id, problem_id, contest_id, created_at, relative_time_s, participant_type, verdict, language, passed_tests | index (handle_id, created_at), (handle_id, problem_id) |
| `attempts` | handle_id, problem_id, context (contest/practice/virtual/upsolve), first_submit_at, solved_at NULL, n_wrong_before_ac | Derived with `core.attempts`; recomputed per handle on sync |
| `rating_changes` | handle_id, contest_id, rank, old_rating, new_rating, rated_at | From `user.rating` |
| `skill_estimates` | handle_id, tag ('_global' = overall), theta, sigma, n_obs, model_version, computed_at | Current snapshot only |
| `recommendation_lists` | id, handle_id, for_date, strategy (ltr/baseline), model_version, generated_at; unique(handle_id, for_date, strategy, model_version) | |
| `recommendation_items` | list_id, rank, problem_id, score, reasons jsonb, solved_at NULL | `solved_at` is set by later syncs, giving the online hit rate |
| `contest_pools` | contest_id, division, old_ratings int[], fetched_at | Cached `contest.ratingChanges` participant pool for the what-if table |
| `llm_summaries` *(stretch)* | handle_id, week, provider, model, text, created_at | Cache |

Expected size: a few hundred demo handles × ~2k submissions is far below Neon's free storage. Training data **never** goes into Neon.

Connection: Neon's **direct** (non-pooled) endpoint with asyncpg. If the pooler is used, set `statement_cache_size=0`.

---

## 4. External data: Codeforces

### Endpoints used
| Method | Used by | Use |
|---|---|---|
| `user.info?handles=` | API sync | Validate handle, profile |
| `user.status?handle=[&from&count]` | API sync, crawler | Submissions. First sync fetches everything in one call; later syncs page until the watermark |
| `user.rating?handle=` | API sync | Rating history for app users |
| `problemset.problems` | API startup if stale > 24 h, nightly, crawler | Catalog, tags, ratings, solvedCount |
| `contest.list?gym=false` | API startup/nightly, crawler | Contests and upcoming contests |
| `contest.ratingChanges?contestId=` | crawler, what-if pool (cached) | Rating histories of sampled users; formula validation; what-if participant pools |
| `user.ratedList?activeOnly=false` | crawler (1 call) | Sampling frame |

### Rate limiting, retries and caching
- **One async limiter per process** spaces calls at least 2.1 s apart. The API runs one worker, so the limiter is global. The nightly job and the crawler run elsewhere, each with its own limiter.
- If a caller would wait more than 30 s for a slot, the API returns **503 with `Retry-After`** instead of queueing without bound.
- **Retries**: exponential backoff with jitter, at most 4 tries, on network errors, 5xx, and `FAILED` + "Call limit exceeded". `FAILED` + "not found" maps to 404 with no retry.
- Timeouts: 60 s read timeout, since large `user.status` responses are several MB.
- **Caching in Postgres**:
  - Handle data is fresh for 1 h (auto-sync on visit only when older); manual refresh is debounced to 5 min.
  - The catalog refreshes when older than 24 h.
  - `contest_pools` are cached permanently, because finished contests never change.
- A generic `User-Agent` names the project and links to the public repo URL.

### Training-data crawl (Day 1 evening, overnight)
1. `user.ratedList?activeOnly=false` (1 call): the sampling frame.
2. `contest.list` (1 call), then `contest.ratingChanges` for **every finished non-gym contest since 2019** (~1,000 calls ≈ 40 min; `contest.list` does not say which contests are rated, so unrated ones return no changes and are recorded as skipped). This supplies sampled users' rating histories as of any time, and full participant pools for validating the rating formula. It runs before sampling because `user.ratedList` has no contest count.
3. Sample: filter to users with **≥ 10 rated contests, counted from the step-2 rating changes** (contests since 2019 only), who were online within the last 6 months. Take a **stratified sample of about 3,000 users** across rating bands, oversampling 1200–2100, with a fixed seed. The sample is saved to disk so a resumed crawl uses the same handles.
4. `user.status` per sampled user: 3,000 calls × 2.1 s ≈ **1.75 h**.
5. `problemset.problems` (1 call).

Total is about **2.5–3 h**, run overnight with a buffer.

**Before the overnight run:**
- Run a **dry run first**: `make crawl ARGS="--limit 20"` (or `cpcoach-ml crawl --limit 20`). The `--limit N` flag crawls only N sampled users and a few contests into a separate `ml/data/raw-dryrun/` directory. Then run `make dataset` on it to confirm parsing, checkpointing and resume work end to end.
- **The machine must not sleep during the crawl.** Keep it on AC power and run under `caffeinate -i` on macOS (e.g. `caffeinate -i make crawl`). If it does sleep, the crawl resumes from its checkpoint on restart.

The crawler is **resumable**: a SQLite checkpoint records finished handles and contests, and raw responses go to `ml/data/raw/*.jsonl.gz`. The crawl date `C` is recorded in the snapshot manifest. Everything is gitignored and never re-crawled.

---

## 5. ML design

### 5.1 Attempts (shared unit of analysis)
An attempt is one (handle, problem, context) group of submissions. Its fields are: solved (any OK verdict), `n_wrong_before_ac`, `first_submit_at`, and `solved_at`.

Context values: `contest`, `practice`, `virtual`, `upsolve`. An upsolve is a practice attempt on a contest the user took part in.

Contest problems are *assigned*. Practice, virtual and upsolve problems are *chosen*, and those are what the recommender learns from. Attempt construction is implemented once in `core.attempts` and used by both the API and ML.

### 5.2 Per-tag skill model (IRT with shrinkage)
**Model.** P(solve | u, p) = σ( k · (R_u + mean_{t ∈ tags(p)} δ_{u,t} − d_p) + b_ctx ), with k = ln10 / 400.
- d_p is the **CF problem rating**. Unrated problems are excluded.
- R_u is the user's rating as of that time. For unrated users it is estimated from solves, with a prior of 1200.
- δ_{u,t} ~ N(0, τ²) acts as **shrinkage**: tags with few attempts stay near the global skill.
- Observations are weighted by exp(−age / h). Recency weighting makes the estimate reflect current form.

**Fit.** Per-user MAP with a few Newton/L-BFGS steps in numpy/scipy (about 40 parameters, a few milliseconds). σ comes from the Laplace approximation.

**Global hyperparameters** (τ, h, b_ctx) are chosen by **next-attempt log loss on the validation period**.

**Evaluation** on the test period: log loss, AUC, Brier score and a calibration plot. Baselines: **rating-only Elo** (δ = 0) and no recency weighting. The per-tag lift over rating-only is the evidence that tag skills mean something. Results go in `ml/reports/skill.md`.

### 5.3 Recommender framing
- **Query**: (user u, anchor T). At most 1 anchor per user per month. Eligible only if u has ≥ 30 prior submissions and ≥ 1 practice/virtual/upsolve solve in (T, T + 14 d]. Training queries are capped at about 20k.
- **Candidates** (≤ 200 per query; `core.candidates`): problems unsolved by u as of T, with rating in [R_u − 300, R_u + 500]. Upsolve candidates are always included. Problems attempted in the 3 days before T are excluded. **Candidate recall is reported.**
- **Graded labels** come from practice, virtual and upsolve solves in (T, T + 14 d]:

| Grade | Meaning |
|---|---|
| 0 | Not solved in the window |
| 1 | Solved, and rating < R_u − 200 |
| 2 | Solved, and rating in [R_u − 200, R_u + 100] |
| 3 | Solved, and rating > R_u + 100, **or** solved after ≥ 1 wrong attempt |

### 5.4 Features (point-in-time as of T; `core.features`; same code online with T = now)
- **User**: R_u, max rating, rating slope over the last 5 contests, number of rated contests, days since last contest, submissions and solve rate over the last 30 days, `_global` θ.
- **Problem**: rating, tag multi-hot (~37), division, index letter, problem age. **Popularity as of T** is computed from crawled solves before T, not live `solvedCount`, which would leak future data. It is shipped as `problem_stats.npz` for serving (no parquet at runtime; §5.7).
- **User × problem**: rating gap; P(solve) from the skill model; min and mean over the problem's tags of (d_p − θ_{u,t}); weakness score (σ-adjusted tag deficit); days since u last practiced these tags; `is_upsolve`; `prior_failed_attempt`.
- `feature_spec.json` (ordered names and dtypes) is written at export and **checked at API startup**.

### 5.5 Training and evaluation
- **Time-based split relative to crawl date C**, with a 14-day purge gap between splits so label windows never cross:

| Split | Anchor window |
|---|---|
| Test | [C − 3 mo − 14 d, C − 14 d] |
| Validation | the 2 months before test, minus the gap |
| Train | everything earlier, from 2022 |

- **Baselines**, evaluated on the same queries and candidates:
  - **B1 popularity**: as-of-T solve count.
  - **B2 heuristic**: weak-tag weight × Gaussian(d_p − (R_u + 100), σ = 150). B2 is also the cold-start fallback in production.
- **Ranker**: LightGBM `lambdarank` (eval at NDCG@10), grouped by query, float32. A small hyperparameter grid is tuned on validation only. **Test is used once** for the reported numbers.
- **Metrics**: **NDCG@10, Recall@10**, and candidate recall, with **95% bootstrap CIs over users** (1,000 resamples). The **paired** bootstrap CI of the difference LTR − B2 is reported. Slices by rating band. One ablation without skill features.
- **Gate** (`make export-model`): the gate passes only if the paired-bootstrap CI lower bound of LTR − B2 NDCG@10 is greater than 0.
  - The export **always** writes `skill.json`, `feature_spec.json`, `problem_stats.npz` and `metadata.json`. `metadata.json` records `gate_passed` (true/false) and the gate metrics (LTR and B2 NDCG@10, the paired difference and its CI).
  - A failed gate skips **only** `ranker.txt`, and any stale `ranker.txt` is removed.
  - If the gate fails, the app ships with **B2 as the default** and the model card says so honestly (see §5.7).
- **Caveats** stated on the model card:
  - The label is a proxy for "productive practice", not causal rating gain.
  - Exposure/popularity bias, which is why B1 is reported.
  - Popularity (B1 and the popularity feature) is estimated from the ~3k sampled users only, not all Codeforces users, so it is noisy for rarely attempted problems.
  - The sample is only 3k users.

### 5.6 Cold start (simple)
| Case | Strategy |
|---|---|
| < 30 submissions or no practice history | Serve **B2 heuristic**, with reasons |
| Unrated | R_u is estimated by fitting the skill model to their solves, with a prior of 1200 |
| Few attempts in a tag | Shrinkage keeps θ_tag ≈ R_u, with a high σ shown in the UI |

### 5.7 Serving
- The bundle in `apps/api/models/` always contains `skill.json` (τ, h, b_ctx), `feature_spec.json`, `problem_stats.npz` and `metadata.json` (crawl date, snapshot hash, git SHA, metrics, split dates, `gate_passed`, gate metrics). It contains `ranker.txt` only if the gate passed (§5.5).
- It is loaded once at startup, and its sha256 is logged.
- **512 MB runtime (Render free):** the bundle must load with **numpy + lightgbm only** (JSON/NPZ, never parquet), and the API process must **not import pandas, polars, pyarrow or duckdb**. Those stay in `ml/`.
- **Docker (task 28):** LightGBM's Linux wheel needs the OpenMP runtime, so the API image must `apt-get install -y --no-install-recommends libgomp1` (slim images lack it; on macOS dev machines it is `brew install libomp`).
- A list is computed on first request per (handle, day): load the handle's attempts and ratings from Neon, run `core.candidates`, `core.features`, predict, take the top 10, and attach reasons via `core.reasons`.
- Example reason: "Weak tag **dp** (θ 1420 ± 90) · est. solve chance 46% · upsolve from Round #…".
- Targets: under 1.5 s compute, under 300 ms when cached.
- The `/today` page can toggle **Model vs Heuristic**; both lists are stored.
- **Gate-failed mode.** This applies if `ranker.txt` is absent **or** `metadata.json` has `gate_passed: false`:
  - The API serves **B2 as the default strategy**. A request with `strategy=ltr` returns the B2 list, with `strategy: "baseline"` and `fallback_reason: "gate_failed"` in the response.
  - `GET /model` reports `gate_passed: false`.
  - The web app **hides the Model/Heuristic toggle**.
  - The model card states that the gate failed and shows the gate metrics.
  - The skill model, features and reasons still work as normal.

### 5.8 Contest features
- **`core.rating`** implements the Codeforces rating update: seeds via Elo win probabilities, the geometric mean of seed and rank, binary search for the needed rating, and the sum-zero and top-group adjustments.
- **Validation** (`ml/reports/rating_formula.md`): recompute the deltas for about 50 recent rated contests from crawled `contest.ratingChanges` (rank + old rating of every participant) and compare to the actual deltas. Report MAE and % exact.
- Participants with fewer than 6 rated contests are excluded or handled separately, because of the post-2020 new-account rating adjustments. The report states which.
- **What-if table** (`GET /handles/{h}/whatif?contest_id=`): the reference pool is the most recent finished rated contest of the same division. Its `old_ratings` are cached in `contest_pools` (1 CF call per division, permanently cached). The user is inserted at their rating, and the table shows Δ for ranks {1, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000}, plus the **break-even rank** where Δ = 0.
- **UI labelling (required):** the table is shown as an **estimate**, with a visible caption such as *"Estimate based on the participant pool of {reference contest name} (most recent rated {division} round). Actual Δ depends on who registers."* The API response includes `reference_contest_id`, `reference_contest_name` and `pool_size` so the UI can render this.

---

## 6. API (`/api/v1`, OpenAPI-documented, no auth)
| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness: model version, DB ping, `cf_last_ok_at` |
| `GET /handles/{h}` | Profile + `last_synced_at`. Returns 404 `not_synced` if never synced |
| `POST /handles/{h}/sync` | Synchronous sync (debounced 5 min); returns sync summary |
| `GET /handles/{h}/analytics/overview` | Solved counts, solve rate, activity by day, streak |
| `GET /handles/{h}/analytics/tags?band=200` | Tag × rating-band matrix (attempts, solves, solve rate) |
| `GET /handles/{h}/analytics/rating-history` | Rating trajectory |
| `GET /handles/{h}/analytics/upsolve` | Unsolved problems from the user's contests within reach + upsolve rate |
| `GET /handles/{h}/skills` | Per-tag θ ± σ, n_obs |
| `GET /handles/{h}/recommendations?strategy=ltr\|baseline` | Today's top 10 with scores and reasons |
| `GET /contests/upcoming` | Upcoming contests (from `contests`) |
| `GET /handles/{h}/whatif?contest_id=` | Rank → Δ table + break-even rank |
| `GET /model` | Model card data from `metadata.json` + online hit rate |
| `GET /handles/{h}/summary` *(stretch)* | LLM weekly summary; falls back to a template |

Conventions:
- Handles validated by `^[A-Za-z0-9_.-]{3,24}$`.
- Error envelope `{error: {code, message}}`.
- `X-Request-ID` on every response.
- **Strict CORS allowlist** of the production Vercel URL and `http://localhost:3000`.
- **In-memory per-IP limits**: 60 req/min overall; 6 syncs/min/IP.

---

## 7. Frontend pages
| Route | Content |
|---|---|
| `/` | Hero, handle search, demo handle links, link to model card |
| `/u/[handle]` | Sync state + refresh button, KPI cards, **RatingChart** (Recharts line with rank-color bands), **TagDifficultyHeatmap** (CSS grid), solve rate by tag, upsolve list |
| `/u/[handle]/today` | 10 **RecommendationCards** (problem link, rating, collapsible tags, reasons, est. solve %), Model/Heuristic toggle, ✓ once solved |
| `/u/[handle]/skills` | **SkillBars** with σ error bars, "weakest 5" callout |
| `/u/[handle]/contests` | Upcoming contests → **WhatIfTable** (rank → Δ, break-even highlighted), labelled **"Estimate"** with a caption naming the most recent same-division contest whose participant pool it is based on |
| `/model` | Model card: data, split dates, B1/B2/LTR table with CIs, skill-model and rating-formula results, online hit rate, caveats |

Implementation notes:
- TanStack Query for client fetching.
- Types generated with `openapi-typescript` from `app.openapi()`, dumped by a script so no server needs to run.
- Tailwind + shadcn/ui; dark mode via the `class` strategy.
- Skeletons while loading and a friendly error state when CF is unavailable.
- **Cold start:** the free Render API sleeps after 15 min idle and takes ~1 min to wake. While the first request is slow, show a **"Waking up the server…"** state rather than an error, using generous timeouts and a retry.

---

## 8. Testing and CI

### Tests
- **cf_client**: respx with recorded JSON fixtures (never the real CF API). Covers parsing, the retry/backoff paths, "not found" → 404, and limiter spacing (fake clock).
- **core**:
  - attempts construction
  - **skill model parameter recovery** on simulated users
  - baselines/candidates sanity
  - **point-in-time leakage test**: features at T are identical after appending rows dated after T, and labels never fall before T
  - **train/serve parity golden test**: the offline path vs the API path (DB-loaded) give identical feature vectors for a fixture user
  - **rating formula** vs a committed `ratingChanges` fixture of one real contest
- **api**: pytest + httpx AsyncClient against a Postgres service container. Sync is tested end-to-end with respx. Endpoints are covered by contract tests.
- **ml**: metric implementations vs `sklearn.metrics.ndcg_score`; a synthetic tiny pipeline smoke test (crawl fixtures → snapshot → train → eval → export) under 60 s.
- **web**: ESLint, `tsc --noEmit`, `next build`.

### GitHub Actions
- **`ci.yml`** runs on PR and push:
  - *python* job: `uv sync --frozen`, ruff, mypy, pytest with a `postgres:16` service.
  - *web* job: pnpm install, lint, typecheck, build.
  - *openapi drift* check: the generated TS types must match the committed ones.
- **`deploy-api.yml`** runs on push to main (path-filtered to the API's inputs) and on `workflow_dispatch`, after CI passes (CI gating added in task 8). Render auto-deploy is **off**, so this workflow is the only deploy path:
  1. Run `alembic upgrade head` against Neon (`DATABASE_URL` secret). Added in task 10.
  2. Call the Render **deploy hook** (`RENDER_DEPLOY_HOOK_URL` secret; never printed).
  3. Poll `/api/v1/health` until `git_sha` equals the pushed commit (Render sets `RENDER_GIT_COMMIT`).
- **`nightly.yml`** runs on cron (02:00 UTC) and `workflow_dispatch`, executing `python -m cpcoach_api.jobs.nightly` with `DATABASE_URL`.
- **Vercel**: Git integration with root `apps/web`, Node 24.x and env `NEXT_PUBLIC_API_BASE_URL`. `apps/web/vercel.json` sets the install and build commands to `npx --yes pnpm@12.26.0 …`, because Vercel's built-in pnpm cannot read the pnpm 12 lockfile. Preview deploys build per PR, but the API's strict CORS allowlist only admits the production URL, so previews cannot load data.

---

## 9. Deployment, cost, security

### ₹0 cost table (no card anywhere; re-verify limits at signup)
| Item | Service | Cost |
|---|---|---|
| Frontend | Vercel Hobby (`cpcoach-sand.vercel.app`) | ₹0 |
| API | Render free web service, Docker, Singapore (`cpcoach-api.onrender.com`; 512 MB, sleeps after 15 min idle) | ₹0 |
| Database | Neon free tier | ₹0 |
| CI/CD + nightly cron | GitHub Actions (public repo) | ₹0 |
| Logs | structlog JSON → Render logs; `/health` | ₹0 |
| LLM (stretch) | Groq or Gemini free tier, server-side key | ₹0 |
| Domain | none (default subdomains) | ₹0 |
| **Total** | | **₹0 / month** |

### Security
- No accounts and no PII; all data is public Codeforces data.
- **Strict CORS allowlist**.
- Handle regex validation; Pydantic validation everywhere; ORM / bound SQL only.
- **Abuse controls**: per-IP in-memory rate limits, sync debounce, a per-handle lock, and a bounded CF wait (503 + `Retry-After`).
- Secrets (`DATABASE_URL`, `RENDER_DEPLOY_HOOK_URL`, stretch LLM key) live only in Render environment variables, GitHub Actions secrets and Vercel env. `.env` is gitignored and `.env.example` is committed.
- The stretch LLM receives **only structured stats**, never code or free text from other users. It is cached and time-limited; on failure the app falls back to a template.

---

## 10. Roadmap — Day 1 to Day 4 (one line = one commit, by you)

### Day 1 — Foundations + crawl kickoff
1. `docs: add project plan and contributor conventions` (PLAN.md, CLAUDE.md)
2. `chore: initialize monorepo with uv workspace, Makefile, MIT license and env example`
3. `feat(cf-client): add typed async Codeforces client with rate limiter and retries`
4. `test(cf-client): add recorded-fixture tests with respx`
5. `feat(ml): add resumable stratified training-data crawler with --limit dry run`. Run the `--limit 20` dry run, then **start the full crawl tonight** under `caffeinate -i` (~2.5 h, runs overnight).
6. `feat(api): scaffold FastAPI service with settings, structlog and health endpoint`
7. `build(api): add Dockerfile and Render deploy workflow`. Deploy hello-world to Render.
8. `ci: add lint, type-check and test workflow`

✅ **End of Day 1**: crawl running; Render serves `/health`; CI green.

### Day 2 — Data, sync, analytics, dashboard
9. `feat(ml): build versioned parquet snapshot from crawl` (first thing; validates the crawl)
10. `feat(db): add schema and initial alembic migration`
11. `feat(sync): sync problem and contest catalog`. Deploy, and **verify CF egress from Render** (re-evaluate the host if blocked).
12. `feat(core): add attempt construction from submissions`
13. `feat(sync): add on-demand handle sync with debounce and per-handle lock`
14. `feat(api): add handle and analytics endpoints`
15. `feat(api): add per-IP rate limiting and strict CORS`
16. `chore(web): scaffold Next.js app with Tailwind and generated API types`
17. `feat(web): add landing page and handle dashboard with rating chart`
18. `feat(web): add tag-by-difficulty heatmap and upsolve list`
19. `feat(core): add per-tag IRT skill model with shrinkage and recency weighting`

✅ **End of Day 2**: real handle dashboard works locally and against Render; snapshot built; skill model implemented and unit-tested.

### Day 3 — ML
20. `feat(ml): tune and evaluate skill model against rating-only baseline`
21. `feat(core): add candidate generation and popularity and heuristic baselines`
22. `feat(core): add point-in-time ranking features`
23. `test(core): add leakage and train-serve parity tests`
24. `feat(ml): build time-split ranking queries with graded labels`
25. `feat(ml): add ranking metrics with bootstrap CIs and evaluate baselines`
26. `feat(ml): train LightGBM lambdarank and write evaluation report`
27. `feat(ml): export gated model bundle to api`

✅ **End of Day 3**: `ml/reports/eval.md` with B1 / B2 / LTR (CIs); bundle committed.

### Day 4 — Serving, contests, UI, launch
28. `feat(api): serve skills and daily recommendations with reasons`
29. `feat(core): implement Codeforces rating formula validated against historical rating changes`
30. `feat(api): add upcoming contests and what-if rank-to-delta endpoint`
31. `feat(web): add recommendations and skills pages`
32. `feat(web): add contest what-if and model card pages`
33. `ci: add nightly refresh workflow`
34. `docs: add README with architecture, screenshots and evaluation results`. Vercel production deploy and CORS set to the prod URL.

✅ **End of Day 4**: **live Vercel URL**, README with Mermaid diagram, `docs/screenshots/`, and the eval results table.

### Stretch (Day 4, only once live)
35. `feat(api): add optional weekly summary via free-tier LLM with template fallback`
36. `feat(web): show weekly summary when available`

### Cut list if behind (cut in this order)
Stretch → skills page (fold it into the dashboard) → Model/Heuristic toggle → what-if UI (keep the formula validation report) → upsolve list.

**Never cut**: the crawl, the eval report with baselines + CIs, the deploy, and the README.

---

## 11. Risks
| Risk | Mitigation |
|---|---|
| CF/Cloudflare throttles Render datacenter egress | Verified on Day 2 (task 11); aggressive DB caching; re-evaluate the host if blocked |
| Render asks the account for card verification | Re-evaluate the host; never add a card (₹0 / no-card constraint) |
| 512 MB RAM on Render free (OOM) | No pandas/polars/pyarrow/duckdb in the API; numpy + lightgbm bundle (JSON/NPZ); 1 worker; first sync of very large handles watched in logs |
| CF API down or slow (especially during contests) | Retries + bounded wait + 503 `Retry-After`; serve cached data with a "stale" badge |
| Synchronous sync is slow for heavy handles (10k+ submissions) | First sync only; 60 s timeout; incremental paging afterwards; UI progress state |
| Render free sleeps after 15 min idle (~1 min cold start); ephemeral disk | "Waking up the server…" UI state with retries; stateless container; model baked into the image. The nightly cron does not keep it warm |
| Neon cold start / free limits | Small footprint; direct endpoint; training data stays in Parquet |
| GitHub cron disabled after 60 days of repo inactivity | Documented; `workflow_dispatch` re-enables it |
| Only 3k users means wide CIs | Paired bootstrap; honest reporting; gate fallback to B2 |
| Label proxy ≠ causal rating gain; popularity bias | B1 baseline, ablation, model-card caveats |
| Train/serve skew | `packages/core` shared; `feature_spec` check; parity test |
| Rating formula mismatch (new-account rules) | Exclude or handle < 6-contest participants; report MAE honestly |
| 4-day slip | Cut list above; the crawl starts Day 1 regardless |

---

## 12. Metrics to report (README / resume)
- **Dataset**: users, submissions, queries crawled; crawl duration.
- **Skill model**: test AUC / log loss vs rating-only Elo.
- **Ranker**: NDCG@10 and Recall@10 for LTR vs B1 vs B2, with 95% CIs and % lift; candidate recall.
- **Rating formula**: MAE vs actual Δ over ~50 contests.
- **System**: sync latency p50/p95 (structlog timings), cached recommendation latency, CI duration, test count/coverage, ₹0/month.
- **Online** (small n, labelled as such): handles synced, recommendation hit rate (solved within 7 days).

---

## 13. Future work (removed from the 4-day scope)
- **Infra**: Redis; Arq/background workers and priority queues; dedicated VM; Caddy; Cloudflare R2; custom domain; nightly `pg_dump` backups; hot-reload model registry and `model_versions` table.
- **Accounts**: GitHub OAuth, sessions, Codeforces handle verification (compile-error proof), preferences, account deletion.
- **Observability**: Sentry, Prometheus/Grafana dashboards and alerts, uptime monitor, k6 load tests, product-events analytics table.
- **ML**: team-draft interleaving / online A/B; quantile contest-delta model; standings-based "solve k problems" scenarios; post-contest analysis; co-solve (ALS) embeddings; MMR diversity re-ranking; uncertainty-driven exploration; diagnostic set for brand-new users; zone-of-proximal-development baseline (P ≈ 0.5); Optuna tuning; scheduled retraining; impression/feedback logging.
- **Product**: LeetCode integration; email digests; LLM explanation of wrong submissions from user code (any paid LLM API).
- **Testing**: Playwright e2e; Vitest component tests.
