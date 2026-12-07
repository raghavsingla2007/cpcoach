"use client";

import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from "recharts";

import { formatDate, formatDelta, formatInt } from "@/lib/format";
import type { RatingHistory } from "@/lib/queries";
import { RANK_TIERS, tierFor } from "@/lib/ranks";

interface Point {
  t: number;
  rating: number;
  delta: number;
  rank: number;
  contest: string;
}

const AXIS_TICK = {
  fill: "var(--color-muted-foreground)",
  fontSize: 11,
  fontFamily: "var(--font-mono)",
};

const yearFmt = new Intl.DateTimeFormat("en", { year: "numeric", timeZone: "UTC" });
const monthYearFmt = new Intl.DateTimeFormat("en", { month: "short", year: "2-digit", timeZone: "UTC" });

/** Calendar-aligned ticks inside [first, last]: Jan 1 every k years, or the 1st every k months. */
export function timeTicks(first: number, last: number, maxTicks = 8): { ticks: number[]; yearly: boolean } {
  const a = new Date(first);
  const b = new Date(last);
  const months = (b.getUTCFullYear() - a.getUTCFullYear()) * 12 + b.getUTCMonth() - a.getUTCMonth();
  const yearly = months > 24;
  const ticks: number[] = [];
  if (yearly) {
    const years = b.getUTCFullYear() - a.getUTCFullYear();
    const step = Math.max(1, Math.ceil(years / maxTicks));
    for (let y = a.getUTCFullYear() + 1; y <= b.getUTCFullYear(); y += step) {
      ticks.push(Date.UTC(y, 0, 1));
    }
  } else {
    const step = [1, 2, 3, 6].find((m) => months / m <= maxTicks) ?? 12;
    for (let i = 1; i <= months; i++) {
      const t = Date.UTC(a.getUTCFullYear(), a.getUTCMonth() + i, 1);
      if ((a.getUTCMonth() + i) % step === 0 && t <= last) ticks.push(t);
    }
  }
  return { ticks, yearly };
}

/** Round rating ticks (multiples of 100/200/250/500) covering [lo, hi]. */
export function ratingTicks(lo: number, hi: number, maxTicks = 7): number[] {
  const step = [100, 200, 250, 500, 1000].find((s) => (hi - lo) / s <= maxTicks) ?? 1000;
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  return ticks;
}

function RatingTooltip({ active, payload }: TooltipContentProps) {
  const p = active ? (payload[0]?.payload as Point | undefined) : undefined;
  if (!p) return null;
  const tier = tierFor(p.rating);
  return (
    <div className="max-w-64 rounded-lg border bg-card px-3 py-2 text-xs shadow-lg">
      <div className="flex items-baseline gap-2">
        <span className="text-lg font-semibold tabular">{formatInt(p.rating)}</span>
        <span className={p.delta >= 0 ? "font-mono text-ok" : "font-mono text-bad"}>
          {formatDelta(p.delta)}
        </span>
        {tier ? <span className="text-muted-foreground">{tier.name}</span> : null}
      </div>
      <p className="mt-1 line-clamp-2 text-muted-foreground">{p.contest}</p>
      <p className="mt-0.5 font-mono text-muted-foreground">
        rank {formatInt(p.rank)} · {formatDate(p.t)}
      </p>
    </div>
  );
}

export function RatingChart({ data }: { data: RatingHistory }) {
  const { points, lo, hi, peak } = useMemo(() => {
    const pts: Point[] = data.points.map((p) => ({
      t: Date.parse(p.rated_at),
      rating: p.new_rating,
      delta: p.delta,
      rank: p.rank,
      contest: p.contest_name ?? `Contest ${p.contest_id}`,
    }));
    const ratings = pts.map((p) => p.rating);
    const min = Math.min(...ratings);
    const max = Math.max(...ratings);
    const peakPoint = pts.reduce<Point | null>(
      (best, p) => (best === null || p.rating > best.rating ? p : best),
      null,
    );
    return {
      points: pts,
      lo: Math.max(0, Math.floor((min - 150) / 100) * 100),
      hi: Math.ceil((max + 150) / 100) * 100,
      peak: peakPoint,
    };
  }, [data]);

  const bands = RANK_TIERS.filter((t) => t.max > lo && t.min < hi).map((t) => ({
    ...t,
    y1: Math.max(t.min, lo),
    y2: Math.min(t.max, hi),
  }));
  const x = timeTicks(points[0]?.t ?? 0, points[points.length - 1]?.t ?? 0);
  const tickFmt = (ms: number) => (x.yearly ? yearFmt : monthYearFmt).format(new Date(ms));

  const summary =
    points.length > 0
      ? `Rating after each of ${points.length} rated contests, from ${formatDate(points[0]!.t)} ` +
        `to ${formatDate(points[points.length - 1]!.t)}. Current ${data.current}, peak ${data.max}.`
      : "No rated contests.";

  return (
    <figure aria-label={summary} className="m-0">
      {/* Height includes the x-axis band, so labels never clip. */}
      <div className="h-72 w-full sm:h-80">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 18, right: 20, bottom: 4, left: 0 }}>
            {bands.map((b) => (
              <ReferenceArea
                key={b.name}
                y1={b.y1}
                y2={b.y2}
                ifOverflow="hidden"
                fill={b.fill}
                fillOpacity={0.13}
                stroke="none"
                label={
                  (b.y2 - b.y1) / (hi - lo) >= 0.07
                    ? {
                        value: b.short,
                        position: "insideTopRight",
                        fill: "var(--color-muted-foreground)",
                        fontSize: 10,
                        fontFamily: "var(--font-mono)",
                      }
                    : undefined
                }
              />
            ))}
            <CartesianGrid vertical={false} stroke="var(--color-border)" strokeWidth={1} />
            <XAxis
              dataKey="t"
              type="number"
              scale="time"
              domain={["dataMin", "dataMax"]}
              ticks={x.ticks}
              tickFormatter={tickFmt}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={{ stroke: "var(--color-border)" }}
              minTickGap={20}
              interval="preserveStartEnd"
            />
            <YAxis
              domain={[lo, hi]}
              ticks={ratingTicks(lo, hi)}
              tick={AXIS_TICK}
              tickLine={false}
              axisLine={false}
              width={44}
              allowDecimals={false}
            />
            <Tooltip
              content={RatingTooltip}
              cursor={{ stroke: "var(--color-muted-foreground)", strokeWidth: 1 }}
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="rating"
              stroke="var(--color-foreground)"
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
              dot={points.length <= 30 ? { r: 2.5, fill: "var(--color-foreground)", strokeWidth: 0 } : false}
              activeDot={{
                r: 5,
                fill: "var(--color-primary)",
                stroke: "var(--color-card)",
                strokeWidth: 2,
              }}
              isAnimationActive={false}
            />
            {peak ? (
              <ReferenceDot
                x={peak.t}
                y={peak.rating}
                r={4.5}
                fill="var(--color-primary)"
                stroke="var(--color-card)"
                strokeWidth={2}
                label={{
                  value: `peak ${peak.rating}`,
                  position: "top",
                  fill: "var(--color-foreground)",
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                }}
              />
            ) : null}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Table view: every value without hovering. */}
      <details className="group mt-3 text-sm">
        <summary className="cursor-pointer select-none text-xs text-muted-foreground hover:text-foreground">
          Show as table
        </summary>
        <div className="mt-2 max-h-72 overflow-auto rounded-md border">
          <table className="w-full text-left text-xs">
            <caption className="sr-only">Rating history, newest first</caption>
            <thead className="sticky top-0 bg-card text-muted-foreground">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium">Date</th>
                <th scope="col" className="px-3 py-2 font-medium">Contest</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Rank</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Δ</th>
                <th scope="col" className="px-3 py-2 text-right font-medium">Rating</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {[...points].reverse().map((p) => (
                <tr key={`${p.t}-${p.contest}`} className="border-t">
                  <td className="px-3 py-1.5 whitespace-nowrap font-mono">{formatDate(p.t)}</td>
                  <td className="px-3 py-1.5">{p.contest}</td>
                  <td className="px-3 py-1.5 text-right font-mono">{formatInt(p.rank)}</td>
                  <td className={`px-3 py-1.5 text-right font-mono ${p.delta >= 0 ? "text-ok" : "text-bad"}`}>
                    {formatDelta(p.delta)}
                  </td>
                  <td className="px-3 py-1.5 text-right font-mono">{p.rating}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
