"use client";

import { AlertTriangle } from "lucide-react";
import Link from "next/link";
import type { ReactNode } from "react";

import { RatingChart } from "@/components/charts/rating-chart";
import { KpiCards, KpiCardsSkeleton } from "@/components/dashboard/kpi-cards";
import { ProfileHeader, ProfileHeaderSkeleton } from "@/components/dashboard/profile-header";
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
import { isNotSynced, useHandleSync, useOverview, useRatingHistory } from "@/lib/queries";
import { cn } from "@/lib/utils";

/** After this long without an answer, assume the free Render instance is waking up. */
const WAKING_AFTER_S = 4;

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
    </div>
  );
}
