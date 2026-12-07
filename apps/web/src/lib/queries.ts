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
        await qc.invalidateQueries({ queryKey: queryKeys.analytics(handle) });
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
