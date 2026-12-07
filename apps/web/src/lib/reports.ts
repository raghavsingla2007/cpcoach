/**
 * Offline results that are not part of the model bundle's `metadata.json` (so `GET /model`
 * does not serve them), copied from the committed reports. Update them together with the
 * reports:
 *
 * - `ml/reports/skill.md`          (make skill-eval): skill model vs baselines, test period
 * - `ml/reports/eval.md`           (make eval): query counts, feature importance, caveats
 * - `ml/reports/rating_formula.md` (make rating-eval): rating formula vs published changes
 */

export interface Interval {
  mean: number;
  lo: number;
  hi: number;
}

// ----------------------------------------------------------------------------- data
export const DATASET = {
  users: 3_000,
  attemptsRated: 2_018_031,
  queries: { train: 20_000, validation: 2_967, test: 3_915 },
  testUsers: 1_648,
  candidatesPerQuery: 200,
  testWithPositiveShare: 0.366,
} as const;

// ----------------------------------------------------------------------------- skill model
export interface SkillRow {
  model: string;
  note: string;
  logLoss: Interval;
  auc: Interval;
  brier: Interval;
}

/** Test period (7 anchors, 85,881 target attempts from 2,092 users); 95% bootstrap CIs. */
export const SKILL_TEST: { targets: number; users: number; rows: SkillRow[] } = {
  targets: 85_881,
  users: 2_092,
  rows: [
    {
      model: "Per-tag IRT (shipped)",
      note: "rating + global offset + per-tag offsets, recency-weighted",
      logLoss: { mean: 0.2606, lo: 0.2489, hi: 0.2721 },
      auc: { mean: 0.7334, lo: 0.7223, hi: 0.7444 },
      brier: { mean: 0.0622, lo: 0.0593, hi: 0.065 },
    },
    {
      model: "No recency weighting",
      note: "same model, all attempts weigh the same",
      logLoss: { mean: 0.269, lo: 0.2572, hi: 0.281 },
      auc: { mean: 0.7249, lo: 0.7137, hi: 0.7358 },
      brier: { mean: 0.0658, lo: 0.0626, hi: 0.0689 },
    },
    {
      model: "Global offset only",
      note: "no per-tag offsets",
      logLoss: { mean: 0.2634, lo: 0.2517, hi: 0.2752 },
      auc: { mean: 0.731, lo: 0.7197, hi: 0.7419 },
      brier: { mean: 0.0624, lo: 0.0594, hi: 0.0652 },
    },
    {
      model: "Rating-only Elo",
      note: "Codeforces rating vs problem rating",
      logLoss: { mean: 0.2894, lo: 0.2758, hi: 0.3028 },
      auc: { mean: 0.703, lo: 0.6903, hi: 0.7153 },
      brier: { mean: 0.066, lo: 0.0625, hi: 0.0692 },
    },
  ],
};

/** Paired differences, shipped model minus baseline. */
export const SKILL_DIFFS = [
  { vs: "Rating-only Elo", logLoss: { mean: -0.0289, lo: -0.0363, hi: -0.0217 }, auc: { mean: 0.0304, lo: 0.0222, hi: 0.0394 } },
  { vs: "Global offset only", logLoss: { mean: -0.0028, lo: -0.0038, hi: -0.0019 }, auc: { mean: 0.0024, lo: 0.0011, hi: 0.0037 } },
  { vs: "No recency weighting", logLoss: { mean: -0.0084, lo: -0.0116, hi: -0.0054 }, auc: { mean: 0.0085, lo: 0.004, hi: 0.0132 } },
] as const;

// ----------------------------------------------------------------------------- ranker extras
/** Gain share of the final LightGBM ranker (top 5 of 64 features). */
export const FEATURE_IMPORTANCE = [
  { feature: "prob_age_days", label: "days since the problem's contest started", share: 0.471 },
  { feature: "prob_log_popularity", label: "log solves among the sampled users (as of T)", share: 0.064 },
  { feature: "rating_gap", label: "problem rating − user rating", share: 0.036 },
  { feature: "skill_gap_min", label: "problem rating − your best skill among its tags", share: 0.033 },
  { feature: "user_subs_30d", label: "user's submissions, last 30 days", share: 0.032 },
] as const;

// ----------------------------------------------------------------------------- rating formula
export const RATING_FORMULA = {
  contests: 50,
  established: { changes: 341_248, mae: 2.54, exact: 0.554, within2: 0.886 },
  newAccounts: { changes: 137_257, mae: 3.04, exact: 0.564 },
  firstContest: { changes: 52_825, mae: 2.78, exact: 0.535 },
  publishedAllInPool: { mae: 11.1, exact: 0.035 },
} as const;

// ----------------------------------------------------------------------------- caveats
export const CAVEATS: string[] = [
  "The label is a proxy for productive practice (a problem you chose and first solved within 14 days), not causal rating gain.",
  "Logged practice has exposure and popularity bias: people solve what they happen to see, above all the latest rounds. That is why the popularity (B1) and contest-recency (B3) baselines are reported.",
  "Popularity (B1, B3 and the popularity feature) is estimated from the 3,000 sampled users only, not all of Codeforces, so it is noisy for rarely attempted problems.",
  "The sample is 3,000 users, oversampled in 1200–2100. Confidence intervals resample users; rating-band slices with few users have wide intervals.",
  "Candidate generation decides what any method can rank. Most test queries (63%) have no positive among their ~200 candidates, so the all-queries numbers are small for every method.",
  "Problem ratings are Codeforces' current ratings; a problem's rating was not known during its own contest.",
  "The skill model predicts attempts people chose to make (94% of which are solved): it measures conditional solve chance, not which unseen problems you could solve. It is over-confident at the top and far too pessimistic below 50%.",
  "Validation also chose the early-stopping round, so validation metrics are optimistic; only the test numbers (evaluated once) are unbiased.",
  "The what-if table assumes the reference round's pool finishing in rating order; the rating-formula error is concentrated in a few rounds whose published changes no public rule reproduces.",
];
