# CLAUDE.md — CPCoach conventions

CPCoach is a Codeforces coach. It syncs a handle and provides tag × difficulty analytics, per-tag IRT skill estimates, daily LightGBM LambdaRank recommendations (evaluated against baselines), and a rating what-if table. The full plan is in `docs/PLAN.md`, and that file is the source of truth for scope.

## Golden rules
- **Never commit.** Do not run `git commit`, `push`, `tag`, `merge`, `rebase`, `reset`, `stash`, `checkout -- <file>` or `init`; the user runs all of these. Read-only git (`status`, `diff`, `log`, `show`) is fine.
- Work **one roadmap task at a time** (`docs/PLAN.md` §10). When the task is done, stop, summarize the changes, give the test results, and propose the conventional commit message from the roadmap.
- **₹0 constraint.** Use only free tiers that need no credit card. No paid APIs (the only LLM use is the optional free-tier Groq/Gemini stretch, tasks 35–36) and no new infrastructure: no Redis, no background workers, no auth, no object storage. Items in PLAN.md §13 "Future work" stay out of scope unless the user asks for them.
- Keep scope to the 4-day plan. If something is out of scope, propose it (don't build it, and don't add it to PLAN.md without asking).
- **Before each task, read the relevant `docs/PLAN.md` section(s)** for that task (e.g. §4 for crawl/sync, §5 for ML, §6 for endpoints) and follow them.
- **Ask before adding any new dependency** (Python or JS) and **before editing `docs/PLAN.md`**.
- **The API stays on Render's free plan.** Never pick a paid instance type or anything that needs a card; if Render asks for card verification, stop and tell the user.

## Stack
- **Python 3.12**, managed by a **uv workspace** with one `uv.lock`.
  - API: FastAPI, Pydantic v2, SQLAlchemy 2.0 async + asyncpg, Alembic, structlog, httpx.
  - ML: pandas/Polars, DuckDB, scikit-learn, LightGBM, scipy, typer.
- **Node 24 LTS** with pnpm: Next.js (App Router), TypeScript strict, Tailwind, shadcn/ui, Recharts, TanStack Query, openapi-typescript.
- **Data**: Neon Postgres in production; Postgres 16 via `docker-compose.yml` locally.
- **Hosting**: web on Vercel Hobby; API on a **Render free web service** (Docker runtime, Singapore, 512 MB RAM, port from Render's `PORT`, **one uvicorn worker**, sleeps after 15 min idle); nightly job on a GitHub Actions cron.
  - **512 MB runtime:** the API must **not import pandas, polars, pyarrow or duckdb** (ML-only). The model bundle must load with **numpy + lightgbm only** (`problem_stats` as `.npz`/JSON, never parquet).
  - Deploys: Render auto-deploy is off; `.github/workflows/deploy-api.yml` calls the Render deploy hook and polls `/api/v1/health` until `git_sha` (from `RENDER_GIT_COMMIT`) matches.

## Layout and placement rules
```
apps/api/      FastAPI service: routers/ → services/ → repositories/ → db/; jobs/nightly.py; models/ (committed bundle)
apps/web/      Next.js app; src/lib/api/ holds GENERATED types only
packages/cf_client/  the ONLY way to call Codeforces (typed models, limiter, retries)
packages/core/       logic shared by ML and API: attempts, skill, candidates, baselines, features, rating, reasons
ml/            crawl → dataset → train → evaluate → export; configs/, reports/ (committed), data/ (gitignored)
render.yaml    Render blueprint (free plan, Docker, Singapore, autoDeploy off)
docs/          PLAN.md, screenshots/
```
- Routers stay thin. Business logic belongs in `services/`; SQL belongs in `repositories/`.
- Any logic used by both training and serving lives **only** in `packages/core`. Never duplicate feature code in `apps/api` or `ml/`.
- Codeforces calls go **only** through `cf_client`, which keeps a single in-process limiter (≥ 2.1 s between calls). Never add a second uvicorn worker: the limiter is per-process.

## Commands (planned; available once the Day 1 scaffolding exists, tasks 2–8)
| Command | Does |
|---|---|
| `make setup` | `uv sync` + `pnpm install` |
| `make db-up` / `make migrate` | Start local Postgres / `alembic upgrade head` |
| `make api` | uvicorn with 1 worker, reload |
| `make web` | `pnpm --dir apps/web dev` |
| `make test` | All pytest suites (`uv run pytest`) |
| `make lint` / `make fmt` / `make typecheck` | ruff check / ruff format / mypy; web: eslint + `tsc --noEmit` |
| `make gen-api` | Dump OpenAPI → regenerate `apps/web/src/lib/api` types |
| `make crawl` / `make dataset` | Training crawl (resumable; dry run with `ARGS="--limit 20"`; run under `caffeinate -i`) / Parquet snapshot |
| `make train` / `make eval` / `make export-model` | Train, write reports, export the gated bundle to `apps/api/models/` |

Package-scoped examples: `uv run --package cpcoach-core pytest`, `pnpm --dir apps/web build`.

## Python style
- ruff format and ruff lint, line length 100. mypy runs everywhere and is **strict** for `packages/*`.
- Full type hints. Pydantic models at API boundaries. Typed SQLAlchemy 2.0 (`Mapped[...]`).
- Async in the API; no blocking I/O on the event loop (offload CPU-heavy inference with `run_in_threadpool`).
- Use structlog with key-value logs. No `print`.
- Configuration comes from pydantic-settings and env vars. Every new setting is added to `.env.example`.

## TypeScript style
- Strict mode, no `any`. API types come only from the generated client; never hand-write them.
- Data fetching happens client-side via TanStack Query against `NEXT_PUBLIC_API_BASE_URL`. Server components are for static content.
- Use Tailwind + shadcn/ui and Recharts. Every data view needs loading and error states, plus a **"Waking up the server…"** state for the ~1 min Render cold start.

## Testing rules
- Every Python code task ships with tests, and the relevant suite must pass before a task is called done. Docs/chore tasks with no code are exempt.
- Web checks are ESLint, `tsc --noEmit` and `next build` (PLAN.md §8). Vitest/Playwright are future work, so don't add them without asking.
- **Never call the real Codeforces API in tests.** Use respx with recorded fixtures in `tests/fixtures/cf/`.
- Any new or changed feature must keep the **point-in-time leakage test** and the **train/serve parity test** green.
- Evaluation uses **time-based splits relative to the crawl date only**, never random splits. The test split is used once per reported result.

## Database
- All schema changes go through new Alembic migrations. Never edit an applied migration.
- Use Neon's direct endpoint with asyncpg. If using the pooler, set `statement_cache_size=0`.
- Training data never goes into Postgres.

## ML conventions
- Configs live in `ml/configs/*.yaml`; seeds are fixed; the crawl date `C` comes from the snapshot manifest.
- `ml/data/` is gitignored. `ml/reports/` and `apps/api/models/` are committed.
- The model bundle may be updated **only** via `make export-model`, which enforces the gate (LTR beats B2 on NDCG@10 with paired-bootstrap CI lower bound > 0). The bundle includes `feature_spec.json`, which is checked at API startup. Never bypass or loosen the gate. If it fails, follow PLAN.md §5.5 (ship B2 as the default and say so on the model card) and tell the user.

## Secrets
- Never commit, print or log `.env` files, `DATABASE_URL`, `RENDER_DEPLOY_HOOK_URL` or LLM keys.
- Secrets live in Render environment variables, GitHub Actions secrets and Vercel env.

## Commit messages (for the user)
Use Conventional Commits: `type(scope): summary`.
- Types: feat, fix, test, docs, chore, build, ci, refactor, perf.
- Scopes: api, web, ml, core, cf-client, sync, db, deploy.
- Never add Co-Authored-By or any other trailers; plain conventional-commit messages only.
