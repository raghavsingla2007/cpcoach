# cpcoach-core

Logic shared by CPCoach's offline ML pipeline (`ml/`) and the API (`apps/api`). Anything
computed both at training time and at serving time lives **only** here, which is what gives
train/serve parity (PLAN.md §1, §5).

| Module | Roadmap task | Purpose |
|---|---|---|
| `attempts` | 12 | Group a handle's submissions into (problem, context) attempts |
| `problems` | 19 | Tag vocabulary, division parsing, numpy problem catalog (canonical row order) |
| `rating_history` | 19 | Effective rating as of T (new-account bonus offsets added back) |
| `skill` | 19 | Per-tag IRT with shrinkage + recency (MAP Newton fit, Laplace sigma) |
| `user_state` | 21 | Everything known about a user as of T (attempts, skills, per-problem state) |
| `popularity` | 21 | As-of-T solve counts from the crawl (frozen counts for serving) |
| `candidates` | 21 | <= 200 candidates per (user, T): upsolves + "trending" rating window |
| `baselines` | 21, 25 | B1 popularity, B2 weak-tag x Gaussian heuristic, B3 contest recency (eval only) |
| `features` | 22 | Point-in-time ranking features + `FEATURE_SPEC` (`feature_spec.json`) |
| `bundle` | 27 | Model bundle files in `apps/api/models/`: loading, sha256 checks, gate mode |
| `reasons` | 28 | Human-readable reasons for a recommendation, from its feature row and the user state |
| `rating` | 29 | Codeforces rating update (published calculator + validated two-pool rule), what-if table |

Only numpy is allowed as a third-party dependency (the API imports core on Render's 512 MB
free plan; `apps/api/tests/test_runtime_footprint.py` enforces it).

Times are Unix seconds (UTC). Problem identifiers are generic: the ML pipeline uses
snapshot `problem_key` strings, the API uses `problems.id` integers.
