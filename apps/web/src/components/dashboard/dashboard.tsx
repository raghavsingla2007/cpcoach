"use client";

import { useState, type ReactNode } from "react";

import { RatingChart } from "@/components/charts/rating-chart";
import { TagDifficultyHeatmap, type HeatMode } from "@/components/charts/tag-difficulty-heatmap";
import { KpiCards, KpiCardsSkeleton } from "@/components/dashboard/kpi-cards";
import { UpsolveList, UpsolveStats } from "@/components/dashboard/upsolve-list";
import { useHandle } from "@/components/handle/handle-shell";
import { SectionError } from "@/components/states";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useOverview, useRatingHistory, useTags, useUpsolve } from "@/lib/queries";
import { cn } from "@/lib/utils";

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

export function Dashboard() {
  const { handle } = useHandle();
  const overview = useOverview(handle, true);
  const history = useRatingHistory(handle, true);
  const [band, setBand] = useState<number>(BAND_OPTIONS[0]);
  const tags = useTags(handle, band, true);
  const [heatMode, setHeatMode] = useState<HeatMode>("expected");
  const upsolve = useUpsolve(handle, UPSOLVE_LIMIT, true);

  return (
    <div className="flex flex-col gap-6">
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
        description="Per tag and problem-rating band. “vs expected” colours each cell by how its solve rate compares with what the skill model expects from your overall level (rating at the time, context, problem rating; no per-tag adjustment), so weak spots show even when you solve almost everything. “Solve rate” shows the raw share. A contest miss you upsolved later counts as one failed and one solved attempt."
        refreshing={tags.isPlaceholderData}
      >
        {tags.data ? (
          tags.data.tags.length > 0 ? (
            <TagDifficultyHeatmap
              data={tags.data}
              band={band}
              onBandChange={setBand}
              bandOptions={BAND_OPTIONS}
              mode={heatMode}
              onModeChange={setHeatMode}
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
