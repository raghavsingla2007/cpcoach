"use client";

import {
  CalendarClock,
  Check,
  ChevronDown,
  ExternalLink,
  History,
  Layers,
  RotateCcw,
  Target,
  TrendingUp,
} from "lucide-react";
import { useState, type ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Tooltip } from "@/components/ui/tooltip";
import { DIFFICULTY_HELP, difficultyLabel, type DifficultyLabel } from "@/lib/difficulty";
import { formatPct, timeAgo } from "@/lib/format";
import type { RecommendedProblem } from "@/lib/queries";
import { tierFor } from "@/lib/ranks";
import { cn } from "@/lib/utils";

const VISIBLE_TAGS = 3;

const REASON_ICONS: Record<string, ReactNode> = {
  upsolve: <History />,
  weak_tag: <Target />,
  recent_contest: <CalendarClock />,
  retry: <RotateCcw />,
  stale_tag: <Layers />,
  stretch: <TrendingUp />,
  consolidate: <TrendingUp />,
  level: <TrendingUp />,
};

const LABEL_STYLE: Record<DifficultyLabel, string> = {
  Comfortable: "border-ok/30 bg-ok/10 text-ok",
  Stretch: "border-primary/40 bg-primary/10 text-primary",
  Hard: "border-bad/30 bg-bad/10 text-bad",
};

export function DifficultyBadge({ p, id }: { p: number; id: string }) {
  const label = difficultyLabel(p);
  return (
    <Tooltip
      id={id}
      content={
        <>
          <span className="block font-medium">{DIFFICULTY_HELP[label]}.</span>
          <span className="mt-1 block text-muted-foreground">
            Estimated chance you solve it if you attempt it:{" "}
            <span className="font-mono text-foreground">{formatPct(p, 1)}</span> (skill model).
          </span>
        </>
      }
    >
      <span
        className={cn(
          "inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium",
          LABEL_STYLE[label],
        )}
      >
        {label}
      </span>
    </Tooltip>
  );
}

export function RecommendationCard({ item, now }: { item: RecommendedProblem; now: number }) {
  const [tagsOpen, setTagsOpen] = useState(false);
  const tier = tierFor(item.rating);
  const solved = item.solved_at !== null;
  const extraTags = item.tags.length - VISIBLE_TAGS;
  const tags = tagsOpen ? item.tags : item.tags.slice(0, VISIBLE_TAGS);
  const reasons = item.reasons.filter((r) => r.kind !== "solve_chance");
  const tipId = `chance-${item.contest_id}-${item.index}`;

  return (
    <Card
      className={cn(
        "flex min-w-0 flex-col gap-3 p-4 transition-colors sm:p-5",
        solved && "border-ok/40 bg-ok/5",
      )}
    >
      <div className="flex items-start gap-3">
        <span
          className={cn(
            "flex size-8 shrink-0 items-center justify-center rounded-md border font-mono text-sm tabular",
            solved ? "border-ok/40 bg-ok/15 text-ok" : "text-muted-foreground",
          )}
          aria-label={solved ? `#${item.rank}, solved` : `#${item.rank}`}
        >
          {solved ? <Check className="size-4" aria-hidden="true" /> : item.rank}
        </span>
        <div className="min-w-0 flex-1">
          <a
            href={item.url}
            target="_blank"
            rel="noreferrer"
            className="group inline-flex max-w-full items-baseline gap-1.5 font-medium hover:text-primary"
          >
            <span className="font-mono text-xs text-muted-foreground group-hover:text-primary">
              {item.contest_id}
              {item.index}
            </span>
            <span className="truncate">{item.name}</span>
            <ExternalLink className="size-3 shrink-0 self-center opacity-60" aria-hidden="true" />
            <span className="sr-only">(opens Codeforces)</span>
          </a>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            <span
              className="rounded-md border px-1.5 py-0.5 font-mono text-xs font-semibold tabular"
              style={{ color: tier?.text }}
              title={tier ? `${tier.name} level` : "Unrated problem"}
            >
              {item.rating ?? "unrated"}
            </span>
            {item.est_solve_chance !== null ? (
              <DifficultyBadge p={item.est_solve_chance} id={tipId} />
            ) : null}
            {item.is_upsolve ? <Badge variant="outline">Upsolve</Badge> : null}
            {solved && item.solved_at ? (
              <Badge variant="ok">
                <Check className="size-3" aria-hidden="true" /> Solved {timeAgo(item.solved_at, now)}
              </Badge>
            ) : null}
          </div>
        </div>
      </div>

      {item.tags.length > 0 ? (
        <div className="flex flex-wrap items-center gap-1.5">
          {tags.map((t) => (
            <span
              key={t}
              className="rounded bg-muted px-1.5 py-0.5 font-mono text-[0.7rem] text-muted-foreground"
            >
              {t}
            </span>
          ))}
          {extraTags > 0 ? (
            <button
              type="button"
              onClick={() => setTagsOpen((v) => !v)}
              aria-expanded={tagsOpen}
              className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[0.7rem] text-muted-foreground hover:text-foreground"
            >
              {tagsOpen ? "fewer" : `+${extraTags} more`}
              <ChevronDown
                className={cn("size-3 transition-transform", tagsOpen && "rotate-180")}
                aria-hidden="true"
              />
            </button>
          ) : null}
        </div>
      ) : null}

      {reasons.length > 0 ? (
        <ul className="flex flex-col gap-1.5 border-t pt-3 text-sm">
          {reasons.map((r, i) => (
            <li key={`${r.kind}-${i}`} className="flex items-start gap-2 text-muted-foreground">
              <span className="mt-0.5 text-primary [&_svg]:size-3.5" aria-hidden="true">
                {REASON_ICONS[r.kind] ?? <TrendingUp />}
              </span>
              <span>{r.text}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </Card>
  );
}
