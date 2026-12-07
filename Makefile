# CPCoach developer tasks. Run `make` or `make help` to list targets.
# Later roadmap tasks add targets for the API, web, DB and ML pipeline (see CLAUDE.md).

SHELL := /bin/bash
.DEFAULT_GOAL := help

WEB_DIR := apps/web
HAS_WEB := $(wildcard $(WEB_DIR)/package.json)
# Python source roots that exist so far (members are added task by task).
PY_SRC  := $(wildcard packages/*/src apps/api/src ml/src)

.PHONY: help setup lint fmt typecheck test api web gen-api db-up db-down migrate crawl crawl-dry dataset dataset-dry skill-eval queries rank-baselines train eval export-model rating-eval nightly clean

help: ## List available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install Python deps (uv, all workspace members) and web deps (pnpm)
	uv sync --all-packages
ifneq ($(HAS_WEB),)
	pnpm --dir $(WEB_DIR) install
endif

lint: ## Lint: ruff check + format check; web: eslint
	uv run ruff check .
	uv run ruff format --check .
ifneq ($(HAS_WEB),)
	pnpm --dir $(WEB_DIR) lint
endif

fmt: ## Auto-format and auto-fix Python code
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Type-check: mypy on Python sources; web: tsc --noEmit
ifneq ($(strip $(PY_SRC)),)
	uv run mypy $(PY_SRC)
else
	@echo "typecheck: no Python sources yet"
endif
ifneq ($(HAS_WEB),)
	pnpm --dir $(WEB_DIR) typecheck
endif

test: ## Run all Python test suites
	uv run pytest

api: ## Run the API locally: uvicorn, 1 worker, reload; host/port from settings (HOST/PORT)
	uv run python -m cpcoach_api --reload

web: ## Run the web app (Next.js dev server on :3000; API URL from apps/web/.env.local)
	pnpm --dir $(WEB_DIR) dev

# OpenAPI -> TypeScript. app.openapi() is dumped by a script (no server needed); CI fails if the
# committed files differ from a fresh run (OpenAPI drift check in .github/workflows/ci.yml).
gen-api: ## Dump the API's OpenAPI document and regenerate apps/web/src/lib/api types
	uv run --package cpcoach-api python -m cpcoach_api.openapi $(WEB_DIR)/src/lib/api/openapi.json
	pnpm --dir $(WEB_DIR) gen:types

# Local Postgres 16 (docker-compose.yml). Tests use the cpcoach_test database on it.
db-up: ## Start local Postgres (docker compose) and wait until it is healthy
	docker compose up -d --wait postgres

db-down: ## Stop local Postgres (data is kept in the named volume)
	docker compose stop postgres

migrate: ## alembic upgrade head against DATABASE_URL (from .env or the environment)
	uv run alembic -c apps/api/alembic.ini upgrade head

# Nightly refresh (.github/workflows/nightly.yml runs the same module against Neon at 02:00 UTC):
# catalog, re-sync of handles viewed in the last 7 days, today's lists, /health ping (if
# API_BASE_URL is set). Uses DATABASE_URL from .env: check it points at local Postgres.
nightly: ## Run the nightly refresh job once against DATABASE_URL
	uv run python -m cpcoach_api.jobs.nightly

# Training-data crawl (PLAN.md §4). Resumable: rerun the same command after Ctrl+C / sleep.
# Run the full crawl under `caffeinate -i make crawl` on macOS so the machine does not sleep.
crawl: ## Full training crawl into ml/data/raw/ (extra flags via ARGS="...")
	uv run cpcoach-ml crawl $(ARGS)

crawl-dry: ## Dry run: 20 users + 20 newest contests into ml/data/raw-dryrun/
	uv run cpcoach-ml crawl --limit 20 $(ARGS)

# Versioned Parquet snapshot (task 9): ml/data/snapshots/<version>/ + manifest.json + LATEST.
dataset: ## Build + validate the Parquet snapshot from ml/data/raw/ (extra flags via ARGS="...")
	uv run cpcoach-ml dataset $(ARGS)

dataset-dry: ## Same, from the dry-run crawl into ml/data/snapshots-dryrun/
	uv run cpcoach-ml dataset --dry-run $(ARGS)

# Skill model (PLAN.md §5.2): tune on validation, evaluate once on test -> ml/reports/skill.md,
# skill_params.json (tuned globals, reused by the export) and figures/.
skill-eval: ## Tune + evaluate the per-tag skill model on the LATEST snapshot (ARGS="...")
	uv run cpcoach-ml skill-eval $(ARGS)

# Ranking queries (PLAN.md §5.3): (user, anchor) queries per split with graded labels, candidates,
# features and baseline scores -> ml/data/ranking/<snapshot>/ (gitignored).
queries: ## Build the time-split ranking queries with graded labels (ARGS="...")
	uv run cpcoach-ml queries $(ARGS)

rank-baselines: ## Evaluate B1/B2 on validation queries with bootstrap CIs (never test)
	uv run cpcoach-ml rank-baselines $(ARGS)

# LightGBM lambdarank (PLAN.md §5.5): `train` tunes on validation only and saves the ranker +
# ablation to ml/data/models/<snapshot>/; `eval` evaluates the pre-declared set on test ONCE
# (refuses a second run for the same ranker) and writes ml/reports/eval.md + eval_results.json.
train: ## Tune + train the LightGBM ranker on validation (never reads test) (ARGS="...")
	uv run cpcoach-ml train $(ARGS)

eval: ## Single test evaluation of the pre-declared set -> ml/reports/eval.md (ARGS="...")
	uv run cpcoach-ml eval $(ARGS)

# Gated bundle (PLAN.md §5.5, §5.7) -> apps/api/models/ (committed). ranker.txt only if the paired
# 95% CI lower bound of LTR - B2 NDCG@10 on test is > 0; never bypass or loosen this gate.
export-model: ## Export the gated model bundle to apps/api/models/ (ARGS="...")
	uv run cpcoach-ml export-model $(ARGS)

# Codeforces rating formula (PLAN.md §5.8) vs crawled rating changes -> ml/reports/rating_formula.md.
rating-eval: ## Validate core.rating on the 50 most recent rated contests (ARGS="...")
	uv run cpcoach-ml rating-eval $(ARGS)

clean: ## Remove caches and build artifacts
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) \
		-not -path './node_modules/*' -prune -exec rm -rf {} +
	rm -rf dist build *.egg-info
