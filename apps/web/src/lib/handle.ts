/** PLAN.md §6: the API validates handles with this exact pattern. */
export const HANDLE_RE = /^[A-Za-z0-9_.-]{3,24}$/;

export const DEMO_HANDLES = ["tourist", "RaghavSingla"] as const;

export function normalizeHandle(raw: string): string {
  return raw.trim().replace(/^@/, "");
}

export function isValidHandle(handle: string): boolean {
  return HANDLE_RE.test(handle);
}

export function handleError(raw: string): string | null {
  const h = normalizeHandle(raw);
  if (h.length === 0) return "Enter a Codeforces handle.";
  if (h.length < 3 || h.length > 24) return "Handles are 3–24 characters long.";
  if (!HANDLE_RE.test(h)) return "Only letters, digits, “_”, “.” and “-” are allowed.";
  return null;
}

export function profileUrl(handle: string): string {
  return `https://codeforces.com/profile/${encodeURIComponent(handle)}`;
}
