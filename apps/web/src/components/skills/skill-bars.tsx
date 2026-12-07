"use client";

import { formatDelta, formatInt } from "@/lib/format";
import type { TagSkill } from "@/lib/queries";
import { cn } from "@/lib/utils";

/** Round the half-width of the axis up to a whole 100 rating points (at least ±100). */
export function axisHalfWidth(tags: readonly TagSkill[]): number {
  const extent = tags.reduce(
    (m, t) => Math.max(m, Math.abs(t.delta) + (t.delta_sigma ?? 0)),
    0,
  );
  return Math.max(100, Math.ceil(extent / 100) * 100);
}

/** The 1-sd interval of the offset lies entirely below / above zero. */
export function offsetVerdict(t: TagSkill): "weaker" | "stronger" | "unclear" {
  const sd = t.delta_sigma ?? 0;
  if (t.delta + sd < 0) return "weaker";
  if (t.delta - sd > 0) return "stronger";
  return "unclear";
}

function pct(value: number, half: number): number {
  return 50 + (50 * Math.max(-half, Math.min(half, value))) / half;
}

/**
 * One row per tag: the tag's skill offset from the overall level (rating points; 0 = the
 * overall skill) with a ± 1 sd whisker. Pure CSS so it stays crisp and accessible; each row is
 * also described in text for screen readers.
 */
export function SkillBars({ tags, overall }: { tags: readonly TagSkill[]; overall: number }) {
  const half = axisHalfWidth(tags);
  const ticks = [-half, -half / 2, 0, half / 2, half];
  return (
    <div>
      <div className="grid grid-cols-[minmax(6rem,11rem)_1fr_4.5rem] items-end gap-x-3 pb-1 text-[0.7rem] text-muted-foreground sm:grid-cols-[minmax(8rem,13rem)_1fr_6rem]">
        <span>Tag · attempts</span>
        <div className="relative h-4" aria-hidden="true">
          {ticks.map((t) => (
            <span
              key={t}
              className="absolute -translate-x-1/2 font-mono tabular"
              style={{ left: `${pct(t, half)}%` }}
            >
              {t === 0 ? "overall" : formatDelta(t)}
            </span>
          ))}
        </div>
        <span className="text-right">Skill</span>
      </div>
      <ul className="flex flex-col">
        {tags.map((t) => {
          const sd = t.delta_sigma ?? 0;
          const verdict = offsetVerdict(t);
          const left = Math.min(pct(0, half), pct(t.delta, half));
          const width = Math.abs(pct(t.delta, half) - pct(0, half));
          return (
            <li
              key={t.tag}
              className="grid grid-cols-[minmax(6rem,11rem)_1fr_4.5rem] items-center gap-x-3 border-t border-border/50 py-1.5 text-sm sm:grid-cols-[minmax(8rem,13rem)_1fr_6rem]"
            >
              <span className="flex min-w-0 items-baseline gap-1.5">
                <span className="truncate" title={t.tag}>
                  {t.tag}
                </span>
                <span className="shrink-0 font-mono text-[0.7rem] text-muted-foreground tabular">
                  {formatInt(t.n_obs)}
                </span>
              </span>
              <div
                className="relative h-5"
                role="img"
                aria-label={`${t.tag}: ${formatDelta(Math.round(t.delta))} ± ${Math.round(sd)} rating points vs your overall skill, from ${t.n_obs} attempts`}
              >
                {ticks.map((tick) => (
                  <span
                    key={tick}
                    aria-hidden="true"
                    className={cn(
                      "absolute inset-y-0 w-px",
                      tick === 0 ? "bg-foreground/40" : "bg-border/60",
                    )}
                    style={{ left: `${pct(tick, half)}%` }}
                  />
                ))}
                <span
                  aria-hidden="true"
                  className={cn(
                    "absolute top-1/2 h-2 -translate-y-1/2 rounded-sm",
                    verdict === "weaker" && "bg-bad/70",
                    verdict === "stronger" && "bg-ok/70",
                    verdict === "unclear" && "bg-muted-foreground/35",
                  )}
                  style={{ left: `${left}%`, width: `${width}%` }}
                />
                <span
                  aria-hidden="true"
                  className="absolute top-1/2 h-px -translate-y-1/2 bg-foreground/70"
                  style={{
                    left: `${pct(t.delta - sd, half)}%`,
                    width: `${pct(t.delta + sd, half) - pct(t.delta - sd, half)}%`,
                  }}
                />
                <span
                  aria-hidden="true"
                  className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-background bg-foreground"
                  style={{ left: `${pct(t.delta, half)}%` }}
                />
              </div>
              <span className="text-right font-mono text-xs tabular">
                {Math.round(overall + t.delta)}
                <span
                  className={cn(
                    "ml-1",
                    verdict === "weaker" && "text-bad",
                    verdict === "stronger" && "text-ok",
                    verdict === "unclear" && "text-muted-foreground",
                  )}
                >
                  {formatDelta(Math.round(t.delta))}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
