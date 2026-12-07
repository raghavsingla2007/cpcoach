"use client";

import { useMemo, useRef, useState, type CSSProperties, type FocusEvent, type PointerEvent } from "react";

import { Button } from "@/components/ui/button";
import { formatInt, formatPct } from "@/lib/format";
import type { TagMatrix } from "@/lib/queries";
import { cn } from "@/lib/utils";

type Cell = TagMatrix["bands"][number];
type Row = TagMatrix["tags"][number];

/** Fewer attempts than this: the rate is noisy, so the cell is drawn faded. */
export const LOW_SAMPLE = 3;
const INITIAL_ROWS = 14;

export function bandLabel(start: number | null | undefined, width: number): string {
  if (start === null || start === undefined) return "Unrated";
  return `${start}–${start + width - 1}`;
}

function bandKey(start: number | null | undefined): string {
  return start === null || start === undefined ? "unrated" : String(start);
}

/**
 * Sequential single-hue fill: heat-0 (0% solved) -> heat-1 (100% solved), mixed in OKLCH.
 * Low-sample cells are faded by halving the mix (not with opacity, which would also fade the
 * label); the label ink is chosen from the faded fill so it keeps its contrast.
 */
export type HeatMode = "expected" | "raw";

/** In "vs expected" mode a gap of this many percentage points (or more) gets full colour. */
export const FULL_GAP = 0.25;

/** Observed minus expected solve rate (null when the model has no prediction). */
export function gap(cell: { solve_rate?: number | null; expected_rate?: number | null }): number | null {
  if (cell.solve_rate === null || cell.solve_rate === undefined) return null;
  if (cell.expected_rate === null || cell.expected_rate === undefined) return null;
  return cell.solve_rate - cell.expected_rate;
}

/**
 * Diverging fill for "vs expected": blue above, red below, the neutral heat-0 at zero. Same
 * fading and ink rules as `heatStyle`.
 */
export function gapStyle(g: number | null, faded = false): CSSProperties {
  if (g === null) {
    return { backgroundColor: "var(--color-heat-0)", color: "var(--color-muted-foreground)" };
  }
  const p = Math.round(Math.min(1, Math.abs(g) / FULL_GAP) * 100 * (faded ? 0.5 : 1));
  const pole = g >= 0 ? "var(--color-div-above)" : "var(--color-div-below)";
  return {
    backgroundColor: `color-mix(in oklch, ${pole} ${p}%, var(--color-heat-0))`,
    color: p >= 55 ? "var(--heat-ink-strong)" : "var(--color-foreground)",
  };
}

function formatGap(g: number): string {
  const pts = Math.round(g * 100);
  return pts > 0 ? `+${pts} pts` : pts < 0 ? `−${Math.abs(pts)} pts` : "±0 pts";
}

export function heatStyle(rate: number | null | undefined, faded = false): CSSProperties {
  const p = Math.round((rate ?? 0) * 100 * (faded ? 0.5 : 1));
  return {
    backgroundColor: `color-mix(in oklch, var(--color-heat-1) ${p}%, var(--color-heat-0))`,
    color: p >= 55 ? "var(--heat-ink-strong)" : "var(--color-foreground)",
  };
}

function describe(tag: string, cell: Cell, width: number): string {
  const g = gap(cell);
  return (
    `${tag}, ${bandLabel(cell.band_start, width)}: ${formatInt(cell.solved)} of ` +
    `${formatInt(cell.attempts)} attempts solved (${formatPct(cell.solve_rate)})` +
    (g === null ? "" : `, expected ${formatPct(cell.expected_rate)} at your level`)
  );
}

interface Hover {
  tag: string;
  cell: Cell;
  x: number;
  y: number;
}

export function TagDifficultyHeatmap({
  data,
  band,
  onBandChange,
  bandOptions,
  mode,
  onModeChange,
}: {
  data: TagMatrix;
  band: number;
  onBandChange: (band: number) => void;
  bandOptions: readonly number[];
  /** "expected" needs `expected_rate` in the data; without it the map falls back to raw. */
  mode: HeatMode;
  onModeChange: (mode: HeatMode) => void;
}) {
  const [showAll, setShowAll] = useState(false);
  const [hover, setHover] = useState<Hover | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  const columns = data.bands;
  const rows = showAll ? data.tags : data.tags.slice(0, INITIAL_ROWS);
  const lookup = useMemo(() => {
    const m = new Map<string, Map<string, Cell>>();
    for (const row of data.tags) {
      m.set(row.tag, new Map(row.cells.map((c) => [bandKey(c.band_start), c])));
    }
    return m;
  }, [data]);
  const hasExpected = columns.some((c) => c.expected_rate !== null && c.expected_rate !== undefined);
  const shown: HeatMode = hasExpected ? mode : "raw";
  const allAttempts = columns.reduce((s, c) => s + c.attempts, 0);
  const allSolved = columns.reduce((s, c) => s + c.solved, 0);

  function show(tag: string, cell: Cell, target: HTMLElement) {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const a = target.getBoundingClientRect();
    const b = wrap.getBoundingClientRect();
    setHover({ tag, cell, x: a.left - b.left + a.width / 2, y: a.top - b.top });
  }
  const onEnter =
    (tag: string, cell: Cell) => (e: PointerEvent<HTMLElement> | FocusEvent<HTMLElement>) =>
      show(tag, cell, e.currentTarget);

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {hasExpected ? (
            <div role="group" aria-label="Colour mode" className="flex rounded-md border p-0.5">
              {(
                [
                  ["expected", "vs expected"],
                  ["raw", "Solve rate"],
                ] as const
              ).map(([m, label]) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onModeChange(m)}
                  aria-pressed={m === shown}
                  className={cn(
                    "rounded px-2.5 py-1 text-xs transition-colors",
                    m === shown
                      ? "bg-secondary text-foreground"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          ) : null}
          <div role="group" aria-label="Rating band width" className="flex rounded-md border p-0.5">
            {bandOptions.map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => onBandChange(w)}
                aria-pressed={w === band}
                className={cn(
                  "rounded px-2.5 py-1 font-mono text-xs transition-colors",
                  w === band
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {w} pts
              </button>
            ))}
          </div>
        </div>
        <Legend mode={shown} />
      </div>

      <div ref={wrapRef} className="relative" onPointerLeave={() => setHover(null)}>
        <div className="overflow-x-auto pb-1">
          <table className="w-full border-separate border-spacing-0.5 text-xs">
            <caption className="sr-only">
              Solve rate by tag (rows) and problem-rating band (columns). Each cell shows the
              number of attempts; colour shows the share solved, or in &quot;vs expected&quot; mode
              how far it is above or below what the skill model expects at your level.
            </caption>
            <thead>
              <tr>
                <th
                  scope="col"
                  className="sticky left-0 z-10 bg-card px-2 py-1 text-left font-medium text-muted-foreground"
                >
                  Tag
                </th>
                {columns.map((c) => (
                  <th
                    key={bandKey(c.band_start)}
                    scope="col"
                    className="px-0.5 py-1 text-center align-bottom font-mono font-normal text-muted-foreground"
                    title={bandLabel(c.band_start, data.band)}
                  >
                    {c.band_start ?? "unr."}
                  </th>
                ))}
                <th scope="col" className="pl-3 text-left font-medium text-muted-foreground">
                  Overall
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <HeatRow
                  key={row.tag}
                  row={row}
                  columns={columns}
                  cells={lookup.get(row.tag)}
                  width={data.band}
                  mode={shown}
                  onEnter={onEnter}
                  onLeave={() => setHover(null)}
                />
              ))}
              <tr>
                <th
                  scope="row"
                  className="sticky left-0 z-10 bg-card px-2 pt-2 text-left font-semibold whitespace-nowrap"
                >
                  All problems
                </th>
                {columns.map((c) => (
                  <td key={bandKey(c.band_start)} className="pt-2">
                    <HeatCell tag="All problems" cell={c} width={data.band} mode={shown} onEnter={onEnter} onLeave={() => setHover(null)} />
                  </td>
                ))}
                <td className="pt-2 pl-3">
                  <RateBar solved={allSolved} attempts={allAttempts} />
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {hover ? (
          <div
            role="tooltip"
            className="pointer-events-none absolute z-20 w-max max-w-60 -translate-x-1/2 -translate-y-full rounded-lg border bg-card px-3 py-2 text-xs shadow-lg"
            style={{ left: hover.x, top: hover.y - 6 }}
          >
            <p className="text-base font-semibold tabular">{formatPct(hover.cell.solve_rate)}</p>
            <p className="text-muted-foreground">
              {formatInt(hover.cell.solved)} of {formatInt(hover.cell.attempts)} attempts solved
            </p>
            {gap(hover.cell) !== null ? (
              <p className="mt-1">
                Expected at your level: {formatPct(hover.cell.expected_rate)}{" "}
                <span className="font-mono tabular">({formatGap(gap(hover.cell) ?? 0)})</span>
              </p>
            ) : hover.cell.band_start === null ? (
              <p className="mt-1 text-muted-foreground">Unrated problems: no expectation.</p>
            ) : null}
            <p className="mt-1 font-mono text-muted-foreground">
              {hover.tag} · {bandLabel(hover.cell.band_start, data.band)}
            </p>
          </div>
        ) : null}
      </div>

      {data.tags.length > INITIAL_ROWS ? (
        <Button variant="ghost" size="sm" className="mt-2" onClick={() => setShowAll((v) => !v)}>
          {showAll ? "Show fewer tags" : `Show all ${data.tags.length} tags`}
        </Button>
      ) : null}
    </div>
  );
}

function HeatRow({
  row,
  columns,
  cells,
  width,
  mode,
  onEnter,
  onLeave,
}: {
  row: Row;
  columns: Cell[];
  cells: Map<string, Cell> | undefined;
  width: number;
  mode: HeatMode;
  onEnter: (tag: string, cell: Cell) => (e: PointerEvent<HTMLElement> | FocusEvent<HTMLElement>) => void;
  onLeave: () => void;
}) {
  return (
    <tr>
      <th
        scope="row"
        className="sticky left-0 z-10 max-w-28 truncate bg-card px-2 text-left font-normal whitespace-nowrap sm:max-w-40"
        title={row.tag}
      >
        {row.tag}
      </th>
      {columns.map((c) => {
        const cell = cells?.get(bandKey(c.band_start));
        return (
          <td key={bandKey(c.band_start)}>
            {cell ? (
              <HeatCell tag={row.tag} cell={cell} width={width} mode={mode} onEnter={onEnter} onLeave={onLeave} />
            ) : (
              <div
                className="flex h-8 min-w-9 items-center justify-center rounded-sm text-muted-foreground/40"
                aria-label={`${row.tag}, ${bandLabel(c.band_start, width)}: no attempts`}
              >
                ·
              </div>
            )}
          </td>
        );
      })}
      <td className="pl-3">
        <RateBar
          solved={row.solved}
          attempts={row.attempts}
          gap={mode === "expected" ? gap(row) : null}
        />
      </td>
    </tr>
  );
}

function HeatCell({
  tag,
  cell,
  width,
  mode,
  onEnter,
  onLeave,
}: {
  tag: string;
  cell: Cell;
  width: number;
  mode: HeatMode;
  onEnter: (tag: string, cell: Cell) => (e: PointerEvent<HTMLElement> | FocusEvent<HTMLElement>) => void;
  onLeave: () => void;
}) {
  const low = cell.attempts < LOW_SAMPLE;
  return (
    <div
      tabIndex={0}
      role="img"
      aria-label={describe(tag, cell, width)}
      onPointerEnter={onEnter(tag, cell)}
      onFocus={onEnter(tag, cell)}
      onBlur={onLeave}
      className={cn(
        "flex h-8 min-w-9 cursor-default items-center justify-center rounded-sm font-mono tabular transition-[filter] outline-offset-1 hover:brightness-110 focus-visible:outline-2 focus-visible:outline-ring",
        low && "italic",
      )}
      style={mode === "expected" ? gapStyle(gap(cell), low) : heatStyle(cell.solve_rate, low)}
    >
      {cell.attempts}
    </div>
  );
}

function RateBar({
  solved,
  attempts,
  gap: g = null,
}: {
  solved: number;
  attempts: number;
  gap?: number | null;
}) {
  const rate = attempts === 0 ? 0 : solved / attempts;
  return (
    <div className="flex items-center gap-2 whitespace-nowrap">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-muted" aria-hidden="true">
        <div className="h-full rounded-full bg-ok" style={{ width: `${rate * 100}%` }} />
      </div>
      <span className="font-mono tabular text-muted-foreground">
        {formatPct(rate)} <span className="text-muted-foreground/70">· {formatInt(attempts)}</span>
        {g !== null ? (
          <span className="ml-1.5 text-foreground" title="vs expected at your level">
            {formatGap(g)}
          </span>
        ) : null}
      </span>
    </div>
  );
}

function Legend({ mode }: { mode: HeatMode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {mode === "expected" ? (
        <div className="flex items-center gap-2">
          <span>below expected</span>
          <span
            aria-hidden="true"
            className="h-2.5 w-28 rounded-sm"
            style={{
              background:
                "linear-gradient(90deg in oklch, var(--color-div-below), var(--color-heat-0), var(--color-div-above))",
            }}
          />
          <span>above (±{Math.round(FULL_GAP * 100)} pts = full)</span>
        </div>
      ) : (
        <div className="flex items-center gap-2">
          <span>0%</span>
          <span
            aria-hidden="true"
            className="h-2.5 w-28 rounded-sm"
            style={{
              background: "linear-gradient(90deg in oklch, var(--color-heat-0), var(--color-heat-1))",
            }}
          />
          <span>100% solved</span>
        </div>
      )}
      <span>numbers = attempts</span>
      <span className="flex items-center gap-1.5">
        <span
          aria-hidden="true"
          className="inline-block size-3 rounded-sm"
          style={mode === "expected" ? gapStyle(FULL_GAP, true) : heatStyle(1, true)}
        />
        faded = fewer than {LOW_SAMPLE}
      </span>
    </div>
  );
}
