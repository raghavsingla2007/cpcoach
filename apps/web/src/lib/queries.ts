"use client";

/**
 * TanStack Query hooks over the generated API types.
 *
 * Sync flow (PLAN.md §1 "Key flows" 1): `GET /handles/{h}`; if it is `404 not_synced` or the
 * profile is `stale` (> 1 h old), `POST /handles/{h}/sync` once, then the analytics queries
 * refetch. Analytics for a stale-but-known handle render immediately from the stored data
 * while the sync runs in the background.
 */
import {
  useMutation,
  useQuery,
  useQueryClient,
  type UseQueryResult,
} from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { apiGet, apiPost, isApiError, type ApiError, type Schemas } from "@/lib/api-client";

export type HandleProfile = Schemas["HandleProfile"];
export type SyncSummary = Schemas["SyncSummary"];
export type Overview = Schemas["Overview"];
export type RatingHistory = Schemas["RatingHistory"];
export type TagMatrix = Schemas["TagMatrix"];
export type Upsolve = Schemas["Upsolve"];
export type Skills = Schemas["Skills"];
export type TagSkill = Schemas["TagSkill"];
export type Recommendations = Schemas["Recommendations"];
export type RecommendedProblem = Schemas["RecommendedProblem"];
export type Strategy = Recommendations["strategy"];
export type ModelCard = Schemas["ModelCard"];
export type ContestOut = Schemas["ContestOut"];
export type UpcomingContests = Schemas["UpcomingContests"];
export type WhatIf = Schemas["WhatIf"];

/** A first sync of a big account plus a cold start can take a couple of minutes. */
const SYNC_TIMEOUT_MS = 180_000;

export const queryKeys = {
  handle: (h: string) => ["handle", h.toLowerCase()] as const,
  profile: (h: string) => ["handle", h.toLowerCase(), "profile"] as const,
  analytics: (h: string) => ["handle", h.toLowerCase(), "analytics"] as const,
  overview: (h: string) => ["handle", h.toLowerCase(), "analytics", "overview"] as const,
  ratingHistory: (h: string) => ["handle", h.toLowerCase(), "analytics", "rating-history"] as const,
  tags: (h: string, band: number) =>
    ["handle", h.toLowerCase(), "analytics", "tags", band] as const,
  upsolve: (h: string, limit: number) =>
    ["handle", h.toLowerCase(), "analytics", "upsolve", limit] as const,
  skills: (h: string) => ["handle", h.toLowerCase(), "skills"] as const,
  recommendations: (h: string, strategy: Strategy) =>
    ["handle", h.toLowerCase(), "recommendations", strategy] as const,
  whatIf: (h: string, contestId: number) =>
    ["handle", h.toLowerCase(), "whatif", contestId] as const,
  model: ["model"] as const,
  upcoming: ["contests", "upcoming"] as const,
};

export function isNotSynced(error: unknown): boolean {
  return isApiError(error) && error.code === "not_synced";
}

export function useHandleSync(handle: string) {
  const qc = useQueryClient();

  const profile = useQuery<HandleProfile, ApiError>({
    queryKey: queryKeys.profile(handle),
    queryFn: ({ signal }) =>
      apiGet("/api/v1/handles/{handle}", { path: { handle } }, { signal }),
    // Short staleness: this is the "is my data fresh?" probe.
    staleTime: 30_000,
  });

  const sync = useMutation<SyncSummary, ApiError>({
    mutationKey: ["sync", handle.toLowerCase()],
    mutationFn: () =>
      apiPost(
        "/api/v1/handles/{handle}/sync",
        { path: { handle } },
        { timeoutMs: SYNC_TIMEOUT_MS },
      ),
    // A cold start can drop the first attempt; Codeforces may be briefly busy.
    retry: (count, error) => error.transient && count < 2,
    retryDelay: (attempt, error) =>
      error.retryAfterS !== null ? Math.min(error.retryAfterS * 1000, 30_000) : 3_000 * (attempt + 1),
    onSuccess: async (summary) => {
      qc.setQueryData(queryKeys.profile(handle), summary.profile);
      if (summary.status === "synced") {
        // Everything derived from the history (analytics, skills, today's lists), not the
        // profile that was just set.
        await qc.invalidateQueries({
          queryKey: queryKeys.handle(handle),
          predicate: (q) => q.queryKey[2] !== "profile",
        });
      }
    },
  });

  const needsSync =
    (profile.isError && isNotSynced(profile.error)) || (profile.data?.stale ?? false);

  // Trigger the automatic sync once per handle visit; the refresh button triggers the rest.
  const autoSynced = useRef<string | null>(null);
  const { mutate } = sync;
  useEffect(() => {
    if (needsSync && autoSynced.current !== handle.toLowerCase()) {
      autoSynced.current = handle.toLowerCase();
      mutate();
    }
  }, [needsSync, handle, mutate]);

  return { profile, sync, needsSync };
}

/** Analytics queries wait for a stored profile (no point asking before the first sync). */
function useAnalytics<T>(
  key: readonly unknown[],
  enabled: boolean,
  fetcher: (signal: AbortSignal) => Promise<T>,
): UseQueryResult<T, ApiError> {
  return useQuery<T, ApiError>({
    queryKey: key,
    queryFn: ({ signal }) => fetcher(signal),
    enabled,
    placeholderData: (prev) => prev, // keep the previous render while refetching
  });
}

export function useOverview(handle: string, enabled: boolean) {
  return useAnalytics<Overview>(queryKeys.overview(handle), enabled, (signal) =>
    apiGet("/api/v1/handles/{handle}/analytics/overview", { path: { handle } }, { signal }),
  );
}

export function useRatingHistory(handle: string, enabled: boolean) {
  return useAnalytics<RatingHistory>(queryKeys.ratingHistory(handle), enabled, (signal) =>
    apiGet("/api/v1/handles/{handle}/analytics/rating-history", { path: { handle } }, { signal }),
  );
}

export function useTags(handle: string, band: number, enabled: boolean) {
  return useAnalytics<TagMatrix>(queryKeys.tags(handle, band), enabled, (signal) =>
    apiGet(
      "/api/v1/handles/{handle}/analytics/tags",
      { path: { handle }, query: { band } },
      { signal },
    ),
  );
}

export function useUpsolve(handle: string, limit: number, enabled: boolean) {
  return useAnalytics<Upsolve>(queryKeys.upsolve(handle, limit), enabled, (signal) =>
    apiGet(
      "/api/v1/handles/{handle}/analytics/upsolve",
      { path: { handle }, query: { limit } },
      { signal },
    ),
  );
}

export function useSkills(handle: string, enabled: boolean) {
  return useAnalytics<Skills>(queryKeys.skills(handle), enabled, (signal) =>
    apiGet("/api/v1/handles/{handle}/skills", { path: { handle } }, { signal }),
  );
}

export function useRecommendations(handle: string, strategy: Strategy, enabled: boolean) {
  return useQuery<Recommendations, ApiError>({
    queryKey: queryKeys.recommendations(handle, strategy),
    queryFn: ({ signal }) =>
      apiGet(
        "/api/v1/handles/{handle}/recommendations",
        { path: { handle }, query: { strategy } },
        { signal },
      ),
    enabled,
    // No placeholder across strategies: showing the other strategy's list under this toggle
    // would be misleading.
  });
}

/** Bundle metadata + online hit rate. Changes only on a deploy. */
export function useModelCard() {
  return useQuery<ModelCard, ApiError>({
    queryKey: queryKeys.model,
    queryFn: ({ signal }) => apiGet("/api/v1/model", {}, { signal }),
    staleTime: 10 * 60_000,
  });
}

export function useUpcomingContests() {
  return useQuery<UpcomingContests, ApiError>({
    queryKey: queryKeys.upcoming,
    queryFn: ({ signal }) => apiGet("/api/v1/contests/upcoming", {}, { signal }),
    staleTime: 10 * 60_000,
  });
}

/** Rank -> Δ estimate for one upcoming contest (null: nothing selected yet). */
export function useWhatIf(handle: string, contestId: number | null) {
  return useQuery<WhatIf, ApiError>({
    queryKey: queryKeys.whatIf(handle, contestId ?? 0),
    queryFn: ({ signal }) =>
      apiGet(
        "/api/v1/handles/{handle}/whatif",
        { path: { handle }, query: { contest_id: contestId ?? 0 } },
        { signal },
      ),
    enabled: contestId !== null,
    staleTime: 10 * 60_000,
  });
}
