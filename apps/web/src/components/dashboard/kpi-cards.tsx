"use client";

import { Flame, Mountain, Percent, Trophy } from "lucide-react";
import type { ReactNode } from "react";

import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { formatDate, formatInt, formatPct, plural } from "@/lib/format";
import type { Overview } from "@/lib/queries";
import { tierFor } from "@/lib/ranks";

function Kpi({
  icon,
  label,
  value,
  detail,
}: {
  icon: ReactNode;
  label: string;
  value: ReactNode;
  detail: ReactNode;
}) {
  return (
    <Card className="p-4 sm:p-5">
      <div className="flex items-center justify-between gap-2">
        <p className="eyebrow truncate">{label}</p>
        <span className="shrink-0 text-muted-foreground [&_svg]:size-4" aria-hidden="true">
          {icon}
        </span>
      </div>
      {/* Proportional figures on the big number (tabular only where numbers align). */}
      <p className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">{value}</p>
      <p className="mt-1 text-xs text-muted-foreground">{detail}</p>
    </Card>
  );
}

export function KpiCards({ overview }: { overview: Overview }) {
  const { problems, attempts, streak } = overview;
  const hardestTier = tierFor(problems.hardest_solved_rating);
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 lg:gap-4">
      <Kpi
        icon={<Trophy />}
        label="Solved"
        value={formatInt(problems.solved)}
        detail={
          problems.solved_last_30d > 0
            ? `+${formatInt(problems.solved_last_30d)} in the last 30 days`
            : `of ${plural(problems.attempted, "problem")} tried`
        }
      />
      <Kpi
        icon={<Percent />}
        label="Solve rate"
        value={formatPct(attempts.solve_rate)}
        detail={`${formatInt(attempts.solved)} of ${plural(attempts.total, "attempt")}`}
      />
      <Kpi
        icon={<Flame />}
        label="Streak"
        value={
          <>
            {formatInt(streak.current)}
            <span className="ml-1 text-base font-normal text-muted-foreground">
              {streak.current === 1 ? "day" : "days"}
            </span>
          </>
        }
        detail={
          streak.last_active_on
            ? `longest ${plural(streak.longest, "day")} · last AC ${formatDate(streak.last_active_on)}`
            : "no accepted submissions yet"
        }
      />
      <Kpi
        icon={<Mountain />}
        label="Hardest solved"
        value={problems.hardest_solved_rating ?? "—"}
        detail={
          problems.hardest_solved_rating !== null
            ? `${hardestTier?.name ?? ""} level · avg solved ${Math.round(problems.avg_solved_rating ?? 0)}`
            : "no rated problem solved yet"
        }
      />
    </div>
  );
}

export function KpiCardsSkeleton() {
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 lg:gap-4" aria-hidden="true">
      {Array.from({ length: 4 }, (_, i) => (
        <Card key={i} className="p-4 sm:p-5">
          <Skeleton className="h-3 w-16" />
          <Skeleton className="mt-3 h-9 w-24" />
          <Skeleton className="mt-2 h-3 w-32" />
        </Card>
      ))}
    </div>
  );
}
