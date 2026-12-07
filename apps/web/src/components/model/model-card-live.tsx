"use client";

import { CheckCircle2, XCircle } from "lucide-react";
import { useState, type ReactNode } from "react";

import { SectionError, WakingUp } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useElapsed } from "@/hooks/use-elapsed";
import { isApiError } from "@/lib/api-client";
import { formatDate, formatInt, formatPct } from "@/lib/format";
import { useModelCard, type ModelCard } from "@/lib/queries";
import { cn } from "@/lib/utils";

const WAKING_AFTER_S = 4;

type Estimate = ModelCard["gate"]["difference"];
type View = "all" | "with_positive";

const METHODS: { key: string; name: string; what: string }[] = [
  { key: "B1", name: "B1 popularity", what: "solve count among sampled users" },
  { key: "B2", name: "B2 heuristic", what: "weak tags × Gaussian around rating + 100 (the fallback)" },
  { key: "B3", name: "B3 contest recency", what: "(1 + solves) / days since the contest" },
  { key: "LTR", name: "LTR", what: "LightGBM LambdaRank, 64 features (shipped)" },
  { key: "LTR-no-skill", name: "LTR − skill features", what: "ablation without the skill model" },
];

const DIFFS: { key: string; name: string }[] = [
  { key: "LTR-B3", name: "LTR − B3 (headline)" },
  { key: "LTR-B2", name: "LTR − B2 (gate)" },
  { key: "LTR-B1", name: "LTR − B1" },
  { key: "LTR-LTR-no-skill", name: "LTR − LTR without skill features" },
];

export function fmt(x: number, digits = 4): string {
  return x.toFixed(digits);
}

export function fmtSigned(x: number, digits = 4): string {
  return `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(digits)}`;
}

export function Ci({ e, signed = false, digits = 4 }: { e: Estimate; signed?: boolean; digits?: number }) {
  const f = signed ? fmtSigned : fmt;
  return (
    <span className="font-mono tabular whitespace-nowrap">
      {f(e.mean, digits)}{" "}
      <span className="text-muted-foreground">
        [{f(e.lo, digits)}, {f(e.hi, digits)}]
      </span>
    </span>
  );
}

/** Paired-difference verdict: the 95% CI is above, below or straddles zero. */
function verdict(e: Estimate): { label: string; className: string } {
  if (e.lo > 0) return { label: "better", className: "text-ok" };
  if (e.hi < 0) return { label: "worse", className: "text-bad" };
  return { label: "tie (CI spans 0)", className: "text-muted-foreground" };
}

export function Block({
  title,
  eyebrow,
  children,
}: {
  title: string;
  eyebrow: string;
  children: ReactNode;
}) {
  return (
    <section className="flex flex-col gap-4">
      <div>
        <p className="eyebrow">{`// ${eyebrow}`}</p>
        <h2 className="mt-1 text-2xl font-bold">{title}</h2>
      </div>
      {children}
    </section>
  );
}

const SPLIT_LABEL = { train: "Train anchors", validation: "Validation anchors", test: "Test anchors" } as const;

function splitDate(iso: string): string {
  return formatDate(iso);
}

function Loaded({ data }: { data: ModelCard }) {
  const [view, setView] = useState<View>("all");
  const metrics = data.test_metrics[view] ?? data.test_metrics.all;
  const gate = data.gate;
  const methodRows = METHODS.flatMap((m) => {
    const row = metrics?.methods[m.key];
    return row ? [{ ...m, row }] : [];
  });
  const diffRows = DIFFS.flatMap((d) => {
    const row = metrics?.differences[d.key];
    return row ? [{ ...d, row }] : [];
  });
  return (
    <>
      <Block eyebrow="data" title="Data and time-based splits">
        <Card className="p-5 text-sm">
          <dl className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
            <div>
              <dt className="text-muted-foreground">Snapshot / crawl date C</dt>
              <dd className="font-mono">
                {data.snapshot} · {splitDate(data.crawl_date)}
              </dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Bundle</dt>
              <dd className="font-mono">
                {data.model_version}
                {data.git_sha ? ` · ${data.git_sha.slice(0, 7)}` : ""} · {data.n_features} features
              </dd>
            </div>
            {(["train", "validation", "test"] as const).map((k) =>
              data.splits[k] ? (
                <div key={k}>
                  <dt className="text-muted-foreground">{SPLIT_LABEL[k]}</dt>
                  <dd className="font-mono">
                    {splitDate(data.splits[k].start)} → {splitDate(data.splits[k].end)}
                  </dd>
                </div>
              ) : null,
            )}
            <div>
              <dt className="text-muted-foreground">Rule</dt>
              <dd>Relative to C, 14-day purge gap between splits; test evaluated once.</dd>
            </div>
          </dl>
        </Card>
      </Block>

      <Block eyebrow="ranker" title={`Test results, NDCG@${data.k} and Recall@${data.k}`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-muted-foreground">
            {metrics ? `${formatInt(metrics.queries)} test queries.` : ""} 95% CIs from 1,000 bootstrap resamples of
            users; differences are paired.
          </p>
          <div role="group" aria-label="Query set" className="flex rounded-md border p-0.5 text-xs">
            {(
              [
                ["all", "All queries"],
                ["with_positive", "≥ 1 positive candidate"],
              ] as const
            ).map(([v, label]) => (
              <button
                key={v}
                type="button"
                onClick={() => setView(v)}
                aria-pressed={view === v}
                className={cn(
                  "rounded px-2.5 py-1 transition-colors",
                  view === v
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        <Card className="overflow-x-auto p-0">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-xs text-muted-foreground">
                <th scope="col" className="px-4 py-2.5 font-medium">Method</th>
                <th scope="col" className="px-4 py-2.5 font-medium">NDCG@{data.k} (95% CI)</th>
                <th scope="col" className="px-4 py-2.5 font-medium">Recall@{data.k} (95% CI)</th>
              </tr>
            </thead>
            <tbody>
              {methodRows.map(({ row, ...m }) => {
                return (
                  <tr key={m.key} className={cn("border-b last:border-0", m.key === "LTR" && "bg-primary/5")}>
                    <th scope="row" className="px-4 py-2.5 text-left font-normal">
                      <span className="font-medium">{m.name}</span>
                      <span className="block text-xs text-muted-foreground">{m.what}</span>
                    </th>
                    <td className="px-4 py-2.5"><Ci e={row.ndcg} /></td>
                    <td className="px-4 py-2.5"><Ci e={row.recall} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
        <Card className="overflow-x-auto p-0">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-xs text-muted-foreground">
                <th scope="col" className="px-4 py-2.5 font-medium">Paired difference</th>
                <th scope="col" className="px-4 py-2.5 font-medium">Δ NDCG@{data.k} (95% CI)</th>
                <th scope="col" className="px-4 py-2.5 font-medium">Δ Recall@{data.k} (95% CI)</th>
                <th scope="col" className="px-4 py-2.5 font-medium">NDCG verdict</th>
              </tr>
            </thead>
            <tbody>
              {diffRows.map(({ row, ...d }) => {
                const v = verdict(row.ndcg);
                return (
                  <tr key={d.key} className="border-b last:border-0">
                    <th scope="row" className="px-4 py-2.5 text-left font-medium">{d.name}</th>
                    <td className="px-4 py-2.5"><Ci e={row.ndcg} signed /></td>
                    <td className="px-4 py-2.5"><Ci e={row.recall} signed /></td>
                    <td className={cn("px-4 py-2.5 text-xs", v.className)}>{v.label}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
        {metrics ? (
          <p className="text-sm text-muted-foreground">
            Candidate recall (positives among the candidates, the same for every method):{" "}
            <Ci e={metrics.candidate_recall} />.
          </p>
        ) : null}
      </Block>

      <Block eyebrow="gate" title="Shipping gate">
        <Card
          className={cn(
            "flex flex-col gap-3 p-5 text-sm",
            gate.passed ? "border-ok/30" : "border-bad/30",
          )}
        >
          <p className="flex items-center gap-2 text-base font-semibold">
            {gate.passed ? (
              <CheckCircle2 className="size-5 text-ok" aria-hidden="true" />
            ) : (
              <XCircle className="size-5 text-bad" aria-hidden="true" />
            )}
            {gate.passed ? "Passed: the ranker ships as the default" : "Failed: the B2 heuristic ships as the default"}
          </p>
          <p className="text-muted-foreground">
            Rule: <span className="text-foreground">{gate.rule}</span>. LTR <Ci e={gate.ltr_ndcg} />{" "}
            vs B2 <Ci e={gate.b2_ndcg} />; difference <Ci e={gate.difference} signed />.
          </p>
          <p className="text-muted-foreground">
            B2 is gated against because it is what ships otherwise. It is a weak baseline, so
            passing is a floor, not evidence that the model is good: the comparison that matters
            is LTR vs B3, above. Default strategy:{" "}
            <Badge variant="outline">{data.default_strategy === "ltr" ? "Model (LTR)" : "Heuristic (B2)"}</Badge>
          </p>
        </Card>
      </Block>

      <Block eyebrow="online" title="Online hit rate">
        <Card className="flex flex-col gap-3 p-5 text-sm">
          <p className="text-muted-foreground">
            <Badge variant="outline" className="mr-1.5">small n</Badge>
            Share of recommended problems solved within {data.online_hit_window_days} days, over
            lists at least that old, from real usage of this deployment. A handful of handles, no
            randomisation: descriptive only, not an evaluation.
          </p>
          {data.online.length === 0 ? (
            <p className="text-muted-foreground">No lists old enough yet.</p>
          ) : (
            <table className="w-full max-w-xl text-sm">
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th scope="col" className="py-2 font-medium">Strategy</th>
                  <th scope="col" className="py-2 text-right font-medium">Handles</th>
                  <th scope="col" className="py-2 text-right font-medium">Lists</th>
                  <th scope="col" className="py-2 text-right font-medium">Solved / items</th>
                  <th scope="col" className="py-2 text-right font-medium">Hit rate</th>
                </tr>
              </thead>
              <tbody>
                {data.online.map((o) => (
                  <tr key={o.strategy} className="border-b last:border-0">
                    <th scope="row" className="py-2 text-left font-medium">
                      {o.strategy === "ltr" ? "Model (LTR)" : "Heuristic (B2)"}
                    </th>
                    <td className="py-2 text-right font-mono tabular">{formatInt(o.handles)}</td>
                    <td className="py-2 text-right font-mono tabular">{formatInt(o.lists)}</td>
                    <td className="py-2 text-right font-mono tabular">
                      {formatInt(o.hits)} / {formatInt(o.items)}
                    </td>
                    <td className="py-2 text-right font-mono tabular">{formatPct(o.hit_rate, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </Block>
    </>
  );
}

/** Everything `GET /model` serves: data and splits, test metrics, gate, online hit rate. */
export function ModelCardLive() {
  const card = useModelCard();
  const slow = useElapsed(card.isPending);
  const failure = card.failureReason;
  if (card.data) return <Loaded data={card.data} />;
  if (card.isError) {
    return <SectionError error={card.error} onRetry={() => card.refetch()} />;
  }
  if (slow >= WAKING_AFTER_S || (isApiError(failure) && failure.kind === "unreachable")) {
    return <WakingUp elapsedS={slow} />;
  }
  return (
    <div className="flex flex-col gap-4" aria-busy="true" aria-label="Loading model card">
      <Skeleton className="h-40 w-full rounded-xl" />
      <Skeleton className="h-72 w-full rounded-xl" />
    </div>
  );
}
