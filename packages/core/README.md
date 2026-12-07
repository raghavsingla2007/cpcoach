# cpcoach-core

Logic shared by CPCoach's offline ML pipeline (`ml/`) and the API (`apps/api`). Anything
computed both at training time and at serving time lives **only** here, which is what gives
train/serve parity (PLAN.md §1, §5).

| Module | Roadmap task | Purpose |
|---|---|---|
| `attempts` | 12 | Group a handle's submissions into (problem, context) attempts |

Times are Unix seconds (UTC). Problem identifiers are generic: the ML pipeline uses
snapshot `problem_key` strings, the API uses `problems.id` integers.
