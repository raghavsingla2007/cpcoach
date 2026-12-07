"use client";

import { AlertTriangle } from "lucide-react";
import Link from "next/link";
import { useState, type ReactNode } from "react";

import { RatingChart } from "@/components/charts/rating-chart";
import { TagDifficultyHeatmap } from "@/components/charts/tag-difficulty-heatmap";
import { KpiCards, KpiCardsSkeleton } from "@/components/dashboard/kpi-cards";
import { ProfileHeader, ProfileHeaderSkeleton } from "@/components/dashboard/profile-header";
import { UpsolveList, UpsolveStats } from "@/components/dashboard/upsolve-list";
import {
  ErrorState,
  SectionError,
  SyncingFromCodeforces,
  WakingUp,
  describeError,
} from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useElapsed } from "@/hooks/use-elapsed";
import { isApiError } from "@/lib/api-client";
import {
  isNotSynced,
  useHandleSync,
  useOverview,
  useRatingHistory,
  useTags,
  useUpsolve,
} from "@/lib/queries";
import { cn } from "@/lib/utils";

/** After this long without an answer, assume the free Render instance is waking up. */
const WAKING_AFTER_S = 4;
const BAND_OPTIONS = [200, 300, 500] as const;
const UPSOLVE_LIMIT = 50;

export function Section({
  title,
  description,
  children,
  className,
  refreshing = false,
}: {
  title: string;
  description?: ReactNode;
  children: ReactNode;
  className?: string;
  refreshing?: boolean;
}) {
  return (
    <Card className={className}>
      <CardHeader>
        <CardTitle className="font-display text-lg">{title}</CardTitle>
        {description ? <CardDescription>{description}</CardDescription> : null}
      </CardHeader>
      {/* Refetch keeps the frame: previous render at reduced opacity, no skeleton flash. */}
      <CardContent className={cn("transition-opacity", refreshing && "opacity-60")}>
        {children}
      </CardContent>
    </Card>
  );
}

function DashboardSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true" aria-label="Loading dashboard">
      <ProfileHeaderSkeleton />
      <KpiCardsSkeleton />
      <Card className="p-5">
        <Skeleton className="h-4 w-32" />
        <Skeleton className="mt-4 h-72 w-full" />
      </Card>
    </div>
  );
}

export function Dashboard({ handle }: { handle: string }) {
  const { profile, sync } = useHandleSync(handle);
  const hasProfile = profile.data !== undefined;
  const overview = useOverview(handle, hasProfile);
  const history = useRatingHistory(handle, hasProfile);
  const [band, setBand] = useState<number>(BAND_OPTIONS[0]);
  const tags = useTags(handle, band, hasProfile);
  const upsolve = useUpsolve(handle, UPSOLVE_LIMIT, hasProfile);

  const failure = profile.failureReason;
  const slowStart = useElapsed(profile.isPending);
  const syncElapsed = useElapsed(sync.isPending);
  const waking =
    profile.isPending &&
    (slowStart >= WAKING_AFTER_S || (isApiError(failure) && failure.kind === "unreachable"));

  // ---------------------------------------------------------------- no stored profile yet
  if (!hasProfile) {
    if (profile.isPending) return waking ? <WakingUp elapsedS={slowStart} /> : <DashboardSkeleton />;
    if (isNotSynced(profile.error)) {
      if (sync.isError) {
        return (
          <ErrorState
            error={sync.error}
            handle={handle}
            onRetry={() => sync.mutate()}
            action={
              <Button variant="outline" asChild>
                <Link href="/">Try another handle</Link>
              </Button>
            }
          />
        );
      }
      return <SyncingFromCodeforces handle={handle} elapsedS={syncElapsed} />;
    }
    return <ErrorState error={profile.error} handle={handle} onRetry={() => profile.refetch()} />;
  }

  // ---------------------------------------------------------------- dashboard
  const data = profile.data;
  return (
    <div className="flex flex-col gap-6">
      <ProfileHeader profile={data} syncing={sync.isPending} onRefresh={() => sync.mutate()} />

      {sync.isError ? (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-lg border border-bad/30 bg-bad/5 px-4 py-3 text-sm"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-bad" aria-hidden="true" />
          <p>
            <span className="font-medium">{describeError(sync.error, handle).title}.</span>{" "}
            <span className="text-muted-foreground">
              Showing data from the last successful sync.
            </span>
          </p>
        </div>
      ) : null}

      {overview.data ? (
        <div className={cn("transition-opacity", overview.isPlaceholderData && "opacity-60")}>
          <KpiCards overview={overview.data} />
        </div>
      ) : overview.isError ? (
        <SectionError error={overview.error} onRetry={() => overview.refetch()} />
      ) : (
        <KpiCardsSkeleton />
      )}

      <Section
        title="Rating"
        description="After each rated contest, over Codeforces' rank bands."
        refreshing={history.isPlaceholderData}
      >
        {history.data ? (
          history.data.points.length > 0 ? (
            <RatingChart data={history.data} />
          ) : (
            <p className="py-10 text-center text-sm text-muted-foreground">
              No rated contests yet — the chart appears after the first one.
            </p>
          )
        ) : history.isError ? (
          <SectionError error={history.error} onRetry={() => history.refetch()} />
        ) : (
          <Skeleton className="h-72 w-full sm:h-80" />
        )}
      </Section>

      <Section
        title="Tags × difficulty"
        description="Share of attempts solved per tag and problem-rating band. A contest miss you upsolved later counts as one failed and one solved attempt."
        refreshing={tags.isPlaceholderData}
      >
        {tags.data ? (
          tags.data.tags.length > 0 ? (
            <TagDifficultyHeatmap
              data={tags.data}
              band={band}
              onBandChange={setBand}
              bandOptions={BAND_OPTIONS}
            />
          ) : (
            <p className="py-10 text-center text-sm text-muted-foreground">
              No attempts on tagged problems yet.
            </p>
          )
        ) : tags.isError ? (
          <SectionError error={tags.error} onRetry={() => tags.refetch()} />
        ) : (
          <Skeleton className="h-96 w-full" />
        )}
      </Section>

      <Section
        title="Upsolve"
        description={
          upsolve.data
            ? `Unsolved problems from contests you took part in, rated up to ${upsolve.data.max_problem_rating} (your rating + 300). Ones you tried during the contest come first.`
            : "Unsolved problems from contests you took part in, within reach."
        }
        refreshing={upsolve.isPlaceholderData}
      >
        {upsolve.data ? (
          <div className="flex flex-col gap-5">
            <UpsolveStats data={upsolve.data} />
            <UpsolveList data={upsolve.data} />
          </div>
        ) : upsolve.isError ? (
          <SectionError error={upsolve.error} onRetry={() => upsolve.refetch()} />
        ) : (
          <div className="flex flex-col gap-3" aria-hidden="true">
            <Skeleton className="h-10 w-48" />
            {Array.from({ length: 5 }, (_, i) => (
              <Skeleton key={i} className="h-12 w-full" />
            ))}
          </div>
        )}
      </Section>
    </div>
  );
}
