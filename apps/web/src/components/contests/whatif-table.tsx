import { Badge } from "@/components/ui/badge";
import { formatDelta, formatInt } from "@/lib/format";
import type { WhatIf } from "@/lib/queries";
import { tierFor } from "@/lib/ranks";
import { cn } from "@/lib/utils";

const DIVISION_NAME: Record<string, string> = {
  div1: "Div. 1",
  div2: "Div. 2",
  div3: "Div. 3",
  div4: "Div. 4",
  "div1+2": "Div. 1 + 2",
};

export function divisionName(division: string | null | undefined): string {
  if (!division) return "—";
  return DIVISION_NAME[division] ?? division;
}

type Row = { kind: "rank"; row: WhatIf["rows"][number] } | { kind: "break-even"; rank: number };

/**
 * Rank → estimated Δ. The break-even rank (worst rank with Δ ≥ 0) is inserted at its place and
 * highlighted; ranks past the reference pool's size are flagged (the calculation clamps them).
 */
export function WhatIfTable({ data }: { data: WhatIf }) {
  const rows: Row[] = data.rows.map((row) => ({ kind: "rank", row }));
  const be = data.break_even_rank;
  if (be !== null && !data.rows.some((r) => r.rank === be)) {
    const at = rows.findIndex((r) => r.kind === "rank" && r.row.rank > be);
    rows.splice(at === -1 ? rows.length : at, 0, { kind: "break-even", rank: be });
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <caption className="caption-bottom pt-3 text-left text-xs leading-relaxed text-muted-foreground">
          <Badge variant="outline" className="mr-1.5 align-middle">
            Estimate
          </Badge>
          Based on the participant pool of{" "}
          <span className="text-foreground">{data.reference_contest_name}</span> (the most recent
          rated {divisionName(data.reference_division)} round, {formatInt(data.pool_size)}{" "}
          participants), assumed to finish in rating order. Actual Δ depends on who registers.
        </caption>
        <thead>
          <tr className="border-b text-left text-xs text-muted-foreground">
            <th scope="col" className="py-2 pr-4 font-medium">
              If you finish
            </th>
            <th scope="col" className="py-2 pr-4 text-right font-medium">
              Δ rating
            </th>
            <th scope="col" className="py-2 text-right font-medium">
              New rating
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            if (r.kind === "break-even") {
              return (
                <tr key="be" className="border-b bg-primary/10">
                  <th scope="row" className="py-2 pr-4 text-left font-mono font-semibold tabular">
                    #{formatInt(r.rank)}
                    <span className="ml-2 font-sans text-xs font-medium text-primary">
                      break-even
                    </span>
                  </th>
                  <td className="py-2 pr-4 text-right font-mono tabular text-muted-foreground">≈ 0</td>
                  <td className="py-2 text-right font-mono tabular text-muted-foreground">
                    {data.rating}
                  </td>
                </tr>
              );
            }
            const { row } = r;
            const isBe = be === row.rank;
            const tier = tierFor(row.new_rating);
            return (
              <tr key={row.rank} className={cn("border-b", isBe && "bg-primary/10")}>
                <th scope="row" className="py-2 pr-4 text-left font-mono font-normal tabular">
                  #{formatInt(row.rank)}
                  {isBe ? (
                    <span className="ml-2 font-sans text-xs font-medium text-primary">
                      break-even
                    </span>
                  ) : null}
                  {row.beyond_pool ? (
                    <span className="ml-2 font-sans text-xs text-muted-foreground">
                      (beyond the pool: last place)
                    </span>
                  ) : null}
                </th>
                <td
                  className={cn(
                    "py-2 pr-4 text-right font-mono font-semibold tabular",
                    row.delta > 0 && "text-ok",
                    row.delta < 0 && "text-bad",
                  )}
                >
                  {formatDelta(row.delta)}
                </td>
                <td className="py-2 text-right font-mono tabular" style={{ color: tier?.text }}>
                  {row.new_rating}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
