/**
 * Difficulty label of a recommended problem from the skill model's P(solve) (the
 * `est_solve_chance` of `GET /handles/{h}/recommendations`).
 *
 * Why labels and not the raw percentage: the model predicts the chance to solve a problem *if
 * you attempt it* in practice, and practice attempts are mostly solved (people pick what they
 * try), so the raw numbers bunch up near the top: on the 2,967 validation queries
 * (`ml/data/ranking/<snapshot>/validation.npz`, never test), the 29,670 items of the LTR top 10
 * have P(solve) quantiles
 *
 *     p5 0.785 · p10 0.867 · p25 0.938 · p33 0.955 · p50 0.976 · p67 0.988 · p75 0.992 · p90 0.997
 *
 * (B2's top 10 is similar: p33 0.939, p67 0.981). The thresholds are those terciles, rounded:
 *
 *     Hard < 0.95 ≤ Stretch < 0.985 ≤ Comfortable
 *
 * which splits the LTR top 10 into 30% / 32% / 37% (B2 top 10: 40% / 33% / 28%), so the
 * label says where a problem sits *among the problems CPCoach recommends*, which is the
 * useful comparison. The exact percentage stays available in a tooltip. Calibration caveat
 * (`ml/reports/skill.md`): at the top end the model is slightly over-confident (mean P̂ 0.982 vs
 * 0.962 observed in the 0.9–1.0 bin), and low predictions are far too pessimistic.
 */
export const HARD_BELOW = 0.95;
export const COMFORTABLE_FROM = 0.985;

export type DifficultyLabel = "Comfortable" | "Stretch" | "Hard";

export function difficultyLabel(p: number): DifficultyLabel {
  if (p >= COMFORTABLE_FROM) return "Comfortable";
  if (p >= HARD_BELOW) return "Stretch";
  return "Hard";
}

/** One-line explanation used in tooltips and the legend. */
export const DIFFICULTY_HELP: Record<DifficultyLabel, string> = {
  Comfortable: "Among the easiest third of recommended problems for you",
  Stretch: "The middle third of recommended problems for you",
  Hard: "Among the hardest third of recommended problems for you",
};
