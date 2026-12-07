"use client";

import { ExternalLink, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useNow } from "@/hooks/use-now";
import { formatInt, timeAgo } from "@/lib/format";
import { profileUrl } from "@/lib/handle";
import type { HandleProfile } from "@/lib/queries";
import { UNRATED_TEXT, tierFor } from "@/lib/ranks";
import { cn } from "@/lib/utils";

export function ProfileHeader({
  profile,
  syncing,
  onRefresh,
}: {
  profile: HandleProfile;
  syncing: boolean;
  onRefresh: () => void;
}) {
  const now = useNow();
  const tier = tierFor(profile.rating);
  const maxTier = tierFor(profile.max_rating);
  return (
    <section className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0">
        <p className="eyebrow">
          {"// "}
          {profile.rank ?? tier?.name ?? "unrated"}
        </p>
        <h1
          className="mt-1 truncate font-display text-4xl font-bold sm:text-5xl"
          style={{ color: tier?.text ?? UNRATED_TEXT }}
        >
          {profile.handle}
        </h1>
        <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-sm">
          <div className="flex gap-1.5">
            <dt className="text-muted-foreground">Rating</dt>
            <dd className="font-mono font-semibold">{profile.rating ?? "—"}</dd>
          </div>
          <div className="flex gap-1.5">
            <dt className="text-muted-foreground">Max</dt>
            <dd className="font-mono font-semibold">
              {profile.max_rating ?? "—"}
              {maxTier ? (
                <span className="ml-1.5 font-sans font-normal text-muted-foreground">
                  ({maxTier.name.toLowerCase()})
                </span>
              ) : null}
            </dd>
          </div>
          <div className="flex gap-1.5">
            <dt className="text-muted-foreground">Contests</dt>
            <dd className="font-mono font-semibold">{formatInt(profile.contest_count)}</dd>
          </div>
        </dl>
      </div>
      <div className="flex shrink-0 flex-col items-start gap-2 sm:items-end">
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" asChild>
            <a href={profileUrl(profile.handle)} target="_blank" rel="noreferrer">
              Codeforces <ExternalLink />
            </a>
          </Button>
          <Button size="sm" onClick={onRefresh} disabled={syncing} aria-busy={syncing}>
            <RefreshCw className={cn(syncing && "animate-spin")} />
            {syncing ? "Syncing…" : "Refresh"}
          </Button>
        </div>
        <p className="text-xs text-muted-foreground" aria-live="polite">
          {syncing
            ? "Fetching new submissions from Codeforces…"
            : now === 0
              ? " "
              : `Synced ${timeAgo(profile.last_synced_at, now)}`}
        </p>
      </div>
    </section>
  );
}

export function ProfileHeaderSkeleton() {
  return (
    <div className="flex flex-col gap-3" aria-hidden="true">
      <Skeleton className="h-3 w-24" />
      <Skeleton className="h-11 w-64" />
      <Skeleton className="h-4 w-80 max-w-full" />
    </div>
  );
}
