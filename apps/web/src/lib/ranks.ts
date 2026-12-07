/**
 * Codeforces rank tiers. Fills are Codeforces' own colours (used as a faint wash behind the
 * rating line); text colours are the same hues adjusted per theme so a handle stays legible on
 * both surfaces (`light-dark()` follows the `color-scheme` set on <html>).
 */
export interface RankTier {
  name: string;
  short: string;
  min: number; // inclusive
  max: number; // exclusive
  fill: string;
  text: string; // CSS colour, theme-aware
}

export const RANK_TIERS: readonly RankTier[] = [
  { name: "Newbie", short: "N", min: -Infinity, max: 1200, fill: "#808080", text: "light-dark(#6b6b6b, #a3a3a3)" },
  { name: "Pupil", short: "P", min: 1200, max: 1400, fill: "#008000", text: "light-dark(#007a00, #5cc95c)" },
  { name: "Specialist", short: "S", min: 1400, max: 1600, fill: "#03a89e", text: "light-dark(#02877f, #3fd1c6)" },
  { name: "Expert", short: "E", min: 1600, max: 1900, fill: "#0000ff", text: "light-dark(#1f1fd1, #8c9bff)" },
  { name: "Candidate Master", short: "CM", min: 1900, max: 2100, fill: "#aa00aa", text: "light-dark(#990099, #e07ae0)" },
  { name: "Master", short: "M", min: 2100, max: 2300, fill: "#ff8c00", text: "light-dark(#c76d00, #ffab4a)" },
  { name: "International Master", short: "IM", min: 2300, max: 2400, fill: "#ff8c00", text: "light-dark(#c76d00, #ffab4a)" },
  { name: "Grandmaster", short: "GM", min: 2400, max: 2600, fill: "#ff0000", text: "light-dark(#d10000, #ff6b6b)" },
  { name: "International Grandmaster", short: "IGM", min: 2600, max: 3000, fill: "#ff0000", text: "light-dark(#d10000, #ff6b6b)" },
  { name: "Legendary Grandmaster", short: "LGM", min: 3000, max: Infinity, fill: "#ff0000", text: "light-dark(#d10000, #ff6b6b)" },
];

export function tierFor(rating: number | null | undefined): RankTier | null {
  if (rating === null || rating === undefined) return null;
  return RANK_TIERS.find((t) => rating >= t.min && rating < t.max) ?? null;
}

export const UNRATED_TEXT = "light-dark(#3a3a3a, #d4d4d4)";
