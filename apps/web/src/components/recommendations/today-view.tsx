"use client";

import { Info } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { useHandle } from "@/components/handle/handle-shell";
import { RecommendationCard } from "@/components/recommendations/recommendation-card";
import { SectionError } from "@/components/states";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useNow } from "@/hooks/use-now";
import { COMFORTABLE_FROM, DIFFICULTY_HELP, HARD_BELOW } from "@/lib/difficulty";
import { formatDate, formatPct } from "@/lib/format";
import {
  useModelCard,
  useRecommendations,
  type Recommendations,
  type Strategy,
} from "@/lib/queries";
import { cn } from "@/lib/utils";

const STRATEGY_LABEL: Record<Strategy, string> = {
  ltr: "Model",
  baseline: "Heuristic",
};

function StrategyToggle({
  value,
  onChange,
}: {
  value: Strategy;
  onChange: (s: Strategy) => void;
}) {
  return (
    <div role="group" aria-label="Ranking strategy" className="flex rounded-md border p-0.5">
      {(["ltr", "baseline"] as const).map((s) => (
        <button
          key={s}
          type="button"
          onClick={() => onChange(s)}
          aria-pressed={s === value}
          className={cn(
            "rounded px-3 py-1 text-sm transition-colors",
            s === value
              ? "bg-secondary font-medium text-foreground"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          {STRATEGY_LABEL[s]}
        </button>
      ))}
    </div>
  );
}

function describeServed(data: Recommendations): string {
  if (data.strategy === "ltr") {
    return "Ranked by the LightGBM LambdaRank model over ~200 candidates (recent contests, upsolves, your weak tags).";
  }
  switch (data.fallback_reason) {
    case "cold_start":
      return "Ranked by the weak-tag heuristic (B2): with fewer than 30 submissions or no practice yet, there is too little history for the model.";
    case "gate_failed":
      return "Ranked by the weak-tag heuristic (B2): the model did not pass its offline shipping gate, so the heuristic is the default.";
    default:
      return "Ranked by the weak-tag heuristic (B2): weak tags first, at about your rating + 100.";
  }
}

function ListSkeleton() {
  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2" aria-busy="true" aria-label="Loading recommendations">
      {Array.from({ length: 10 }, (_, i) => (
        <Card key={i} className="flex flex-col gap-3 p-5">
          <div className="flex gap-3">
            <Skeleton className="size-8" />
            <div className="flex-1">
              <Skeleton className="h-4 w-3/4" />
              <Skeleton className="mt-2 h-4 w-32" />
            </div>
          </div>
          <Skeleton className="h-12 w-full" />
        </Card>
      ))}
    </div>
  );
}

export function TodayView() {
  const { handle } = useHandle();
  const now = useNow();
  const [strategy, setStrategy] = useState<Strategy>("ltr");
  const model = useModelCard();
  const recs = useRecommendations(handle, strategy, true);

  // The toggle only makes sense when a ranker ships (PLAN.md §5.7 gate-failed mode). Hidden
  // until the model card says so, so it never flashes in and out.
  const showToggle =
    model.data?.gate_passed === true && recs.data?.fallback_reason !== "gate_failed";
  const data = recs.data;
  const solved = data?.items.filter((i) => i.solved_at !== null).length ?? 0;

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="font-display text-2xl font-bold">Today&apos;s problems</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            {data ? (
              <>
                {formatDate(data.for_date)} (UTC) · {solved} of {data.items.length} solved ·
                a new list every day at 00:00 UTC
              </>
            ) : (
              "Ten problems picked for you, refreshed daily at 00:00 UTC."
            )}
          </p>
        </div>
        {showToggle ? <StrategyToggle value={strategy} onChange={setStrategy} /> : null}
      </div>

      {data ? (
        <p className="flex items-start gap-2 text-sm text-muted-foreground">
          <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span>
            {describeServed(data)}{" "}
            <Link href="/model" className="text-primary underline-offset-4 hover:underline">
              How it is evaluated
            </Link>
          </span>
        </p>
      ) : null}

      {data ? (
        data.items.length > 0 ? (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {data.items.map((item) => (
              <RecommendationCard key={`${item.contest_id}${item.index}`} item={item} now={now} />
            ))}
          </div>
        ) : (
          <Card className="px-6 py-10 text-center text-sm text-muted-foreground">
            No candidates today — every recent problem near your level is already solved.
          </Card>
        )
      ) : recs.isError ? (
        <SectionError error={recs.error} onRetry={() => recs.refetch()} />
      ) : (
        <ListSkeleton />
      )}

      <Card className="p-4 text-xs leading-relaxed text-muted-foreground sm:p-5">
        <p className="font-medium text-foreground">Reading the labels</p>
        <ul className="mt-2 grid gap-1 sm:grid-cols-3">
          <li>
            <span className="font-medium text-ok">Comfortable</span> — {DIFFICULTY_HELP.Comfortable}{" "}
            (est. ≥ {formatPct(COMFORTABLE_FROM, 1)}).
          </li>
          <li>
            <span className="font-medium text-primary">Stretch</span> — {DIFFICULTY_HELP.Stretch}.
          </li>
          <li>
            <span className="font-medium text-bad">Hard</span> — {DIFFICULTY_HELP.Hard} (est. &lt;{" "}
            {formatPct(HARD_BELOW)}).
          </li>
        </ul>
        <p className="mt-2">
          The thresholds are the terciles of the skill model&apos;s solve chance over recommended
          lists on held-out data; hover a label for the exact estimate. A ✓ appears once a later
          sync sees the problem solved.
        </p>
      </Card>
    </div>
  );
}
