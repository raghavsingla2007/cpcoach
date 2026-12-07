"use client";

import { ExternalLink } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatDate, formatInt, formatPct } from "@/lib/format";
import type { Upsolve } from "@/lib/queries";
import { tierFor } from "@/lib/ranks";

const PAGE = 10;
const MAX_TAGS = 3;

export function UpsolveStats({ data }: { data: Upsolve }) {
  const { missed, upsolved, upsolve_rate } = data.stats;
  return (
    <div className="flex flex-wrap items-end gap-x-8 gap-y-2">
      <div>
        <p className="eyebrow">Upsolve rate</p>
        <p className="mt-1 text-3xl font-semibold">{formatPct(upsolve_rate)}</p>
      </div>
      <p className="max-w-md pb-1 text-sm text-muted-foreground">
        {missed === 0
          ? "No contest misses yet: every problem you attempted live, you solved."
          : `Of ${formatInt(missed)} problems you attempted in a contest but didn't solve there, you solved ${formatInt(upsolved)} afterwards.`}
      </p>
    </div>
  );
}

export function UpsolveList({ data }: { data: Upsolve }) {
  const [visible, setVisible] = useState(PAGE);
  const problems = data.problems.slice(0, visible);

  if (data.problems.length === 0) {
    return (
      <p className="rounded-lg border px-4 py-8 text-center text-sm text-muted-foreground">
        Nothing left to upsolve within reach (problems rated up to {data.max_problem_rating} from
        contests you took part in). Nice.
      </p>
    );
  }

  return (
    <div>
      <ol className="divide-y rounded-lg border">
        {problems.map((p) => {
          const tier = tierFor(p.rating);
          const extra = p.tags.length - MAX_TAGS;
          return (
            <li key={`${p.contest_id}${p.index}`} className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:gap-4">
              <div className="min-w-0 flex-1">
                <a
                  href={p.url}
                  target="_blank"
                  rel="noreferrer"
                  className="group inline-flex max-w-full items-center gap-1.5 font-medium hover:text-primary"
                >
                  <span className="shrink-0 font-mono text-muted-foreground group-hover:text-primary">
                    {p.contest_id}
                    {p.index}
                  </span>
                  <span className="truncate">{p.name}</span>
                  <ExternalLink className="size-3.5 shrink-0 opacity-0 transition-opacity group-hover:opacity-100" aria-hidden="true" />
                  <span className="sr-only">(opens Codeforces)</span>
                </a>
                <p className="mt-0.5 truncate text-xs text-muted-foreground">
                  {p.contest_name ?? `Contest ${p.contest_id}`} · {formatDate(p.participated_at)}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 sm:justify-end">
                {p.tried ? <Badge variant="bad">tried in contest</Badge> : null}
                {p.tags.slice(0, MAX_TAGS).map((t) => (
                  <Badge key={t} variant="secondary" className="font-normal">
                    {t}
                  </Badge>
                ))}
                {extra > 0 ? (
                  <Badge variant="outline" className="font-normal text-muted-foreground" title={p.tags.slice(MAX_TAGS).join(", ")}>
                    +{extra}
                  </Badge>
                ) : null}
                <span className="ml-1 inline-flex w-14 items-center justify-end gap-1.5 font-mono text-sm">
                  {tier ? (
                    <span aria-hidden="true" className="size-2 rounded-full" style={{ backgroundColor: tier.fill }} />
                  ) : null}
                  <span>{p.rating ?? "—"}</span>
                  <span className="sr-only">{tier ? `(${tier.name})` : "(unrated)"}</span>
                </span>
              </div>
            </li>
          );
        })}
      </ol>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
        <span>
          Showing {problems.length} of {formatInt(data.total)}
          {data.total > data.problems.length ? ` (the ${data.problems.length} most relevant are loaded)` : ""}
        </span>
        {visible < data.problems.length ? (
          <Button variant="ghost" size="sm" onClick={() => setVisible((v) => v + PAGE)}>
            Show {Math.min(PAGE, data.problems.length - visible)} more
          </Button>
        ) : null}
      </div>
    </div>
  );
}
