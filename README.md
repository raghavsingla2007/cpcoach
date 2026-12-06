# CPCoach

A personalized competitive-programming coach for Codeforces: tag × difficulty analytics,
per-tag skill estimates, a daily LightGBM LambdaRank problem list evaluated against baselines,
and a rating what-if table for upcoming contests.

> 🚧 Work in progress. A full README (architecture, screenshots, evaluation results, live URL)
> lands at the end of the build. See [`docs/PLAN.md`](docs/PLAN.md) for the plan.

## Quickstart (development)

Requirements: [uv](https://docs.astral.sh/uv/) (installs Python 3.12 from `.python-version`),
Node 24 LTS (`.nvmrc`) with pnpm, Docker.

```bash
cp .env.example .env
make setup
make help
```

## License

[MIT](LICENSE)
