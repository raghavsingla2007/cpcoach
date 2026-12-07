"use client";

import { AlertTriangle, ExternalLink } from "lucide-react";
import { useState } from "react";

import { WhatIfTable, divisionName } from "@/components/contests/whatif-table";
import { Section } from "@/components/dashboard/dashboard";
import { useHandle } from "@/components/handle/handle-shell";
import { SectionError } from "@/components/states";
import { Skeleton } from "@/components/ui/skeleton";
import { isApiError } from "@/lib/api-client";
import { formatInt } from "@/lib/format";
import { useUpcomingContests, useWhatIf, type ContestOut } from "@/lib/queries";
import { cn } from "@/lib/utils";

const startFmt = new Intl.DateTimeFormat("en", {
  weekday: "short",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

function formatDuration(s: number): string {
  if (s >= 2 * 86_400) return `${Math.round(s / 86_400)} days`;
  const h = Math.floor(s / 3600);
  const m = Math.round((s % 3600) / 60);
  return m ? `${h} h ${m} min` : `${h} h`;
}

/**
 * Codeforces' rated ranges per division (who gets a rating change). Div. 1 is open only from
 * 1900; Div. 1 + 2 rounds are rated for everyone.
 */
const RATED_RANGE: Record<string, { min?: number; below?: number }> = {
  div1: { min: 1900 },
  div2: { below: 2100 },
  div3: { below: 1600 },
  div4: { below: 1400 },
};

export function eligibilityNote(division: string | null, rating: number | null): string | null {
  if (!division || rating === null) return null;
  const range = RATED_RANGE[division];
  if (!range) return null;
  if (range.below !== undefined && rating >= range.below) {
    return `${divisionName(division)} is rated only below ${range.below}; at ${rating} this round would be unrated for you. The table shows the change if it counted.`;
  }
  if (range.min !== undefined && rating < range.min) {
    return `${divisionName(division)} is open from ${range.min}; at ${rating} you would take the parallel Div. 2 round instead.`;
  }
  return null;
}

function ContestList({
  contests,
  selected,
  onSelect,
}: {
  contests: ContestOut[];
  selected: number | null;
  onSelect: (id: number) => void;
}) {
  return (
    <ul className="flex flex-col gap-1.5" aria-label="Upcoming contests">
      {contests.map((c) => {
        const usable = c.division !== null;
        const active = c.id === selected;
        return (
          <li key={c.id}>
            <button
              type="button"
              disabled={!usable}
              onClick={() => onSelect(c.id)}
              aria-pressed={active}
              className={cn(
                "flex w-full flex-col gap-0.5 rounded-lg border px-3 py-2.5 text-left text-sm transition-colors",
                active && "border-primary bg-primary/10",
                !active && usable && "hover:border-primary/60 hover:bg-muted/50",
                !usable && "cursor-not-allowed opacity-60",
              )}
            >
              <span className="font-medium">{c.name}</span>
              <span className="text-xs text-muted-foreground">
                {c.start_time ? startFmt.format(new Date(c.start_time)) : "Start time unknown"} ·{" "}
                {formatDuration(c.duration_s)}
                {usable ? ` · ${divisionName(c.division)}` : " · no what-if (not a Div. round)"}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function WhatIfPanel({ contestId, contest }: { contestId: number; contest: ContestOut }) {
  const { handle, profile } = useHandle();
  const whatIf = useWhatIf(handle, contestId);
  const note = eligibilityNote(contest.division, profile.rating ?? null);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-display text-lg font-semibold">{contest.name}</h3>
        <a
          href={contest.url}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
        >
          Contest page <ExternalLink className="size-3" aria-hidden="true" />
        </a>
      </div>
      {note ? (
        <p className="flex items-start gap-2 rounded-lg border border-primary/30 bg-primary/5 px-3 py-2 text-xs">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-primary" aria-hidden="true" />
          {note}
        </p>
      ) : null}
      {whatIf.data ? (
        <>
          <p className="text-sm text-muted-foreground">
            From your rating{" "}
            <span className="font-mono text-foreground">{whatIf.data.rating}</span>
            {whatIf.data.effective_rating !== whatIf.data.rating
              ? ` (${whatIf.data.effective_rating} effective, new-account offset)`
              : ""}
            {whatIf.data.break_even_rank !== null ? (
              <>
                , you break even around rank{" "}
                <span className="font-mono text-foreground">
                  #{formatInt(whatIf.data.break_even_rank)}
                </span>
                .
              </>
            ) : (
              ": no rank in this pool breaks even."
            )}
          </p>
          <WhatIfTable data={whatIf.data} />
          {whatIf.data.assumptions.length > 0 ? (
            <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
              {whatIf.data.assumptions.map((a) => (
                <li key={a}>{a}</li>
              ))}
            </ul>
          ) : null}
        </>
      ) : whatIf.isError ? (
        isApiError(whatIf.error) &&
        (whatIf.error.code === "no_reference_contest" ||
          whatIf.error.code === "division_unknown") ? (
          <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
            {whatIf.error.message}
          </p>
        ) : (
          <SectionError error={whatIf.error} onRetry={() => whatIf.refetch()} />
        )
      ) : (
        <div className="flex flex-col gap-2" aria-busy="true" aria-label="Loading estimate">
          <Skeleton className="h-4 w-64" />
          {Array.from({ length: 10 }, (_, i) => (
            <Skeleton key={i} className="h-8 w-full" />
          ))}
        </div>
      )}
    </div>
  );
}

export function ContestsView() {
  const upcoming = useUpcomingContests();
  const [picked, setPicked] = useState<number | null>(null);
  const contests = upcoming.data?.contests ?? [];
  const selected = picked ?? contests.find((c) => c.division !== null)?.id ?? null;
  const contest = contests.find((c) => c.id === selected);

  return (
    <Section
      title="Upcoming contests: what if?"
      description="Pick a round to see the rating change you would get at each finishing place, from the Codeforces rating formula (validated to a mean error of 2.5 points on 50 past rounds). It is an estimate: the real pool is only known once registration closes."
    >
      {upcoming.data ? (
        contests.length === 0 ? (
          <p className="py-10 text-center text-sm text-muted-foreground">
            No upcoming contests in the catalog right now.
          </p>
        ) : (
          <div className="grid gap-6 lg:grid-cols-[minmax(0,22rem)_1fr]">
            <ContestList contests={contests} selected={selected} onSelect={setPicked} />
            {contest && selected !== null ? (
              <WhatIfPanel key={selected} contestId={selected} contest={contest} />
            ) : (
              <p className="py-10 text-center text-sm text-muted-foreground">
                None of the upcoming contests is a Div. 1/2/3/4 round, so there is no reference
                pool to estimate from.
              </p>
            )}
          </div>
        )
      ) : upcoming.isError ? (
        <SectionError error={upcoming.error} onRetry={() => upcoming.refetch()} />
      ) : (
        <div className="grid gap-6 lg:grid-cols-[22rem_1fr]" aria-hidden="true">
          <div className="flex flex-col gap-2">
            {Array.from({ length: 5 }, (_, i) => (
              <Skeleton key={i} className="h-14 w-full" />
            ))}
          </div>
          <Skeleton className="h-96 w-full" />
        </div>
      )}
    </Section>
  );
}
