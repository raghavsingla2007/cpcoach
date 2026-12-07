import type { Metadata } from "next";

import { Block, Ci, ModelCardLive } from "@/components/model/model-card-live";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { Card } from "@/components/ui/card";
import { formatInt, formatPct } from "@/lib/format";
import {
  CAVEATS,
  DATASET,
  FEATURE_IMPORTANCE,
  RATING_FORMULA,
  SKILL_DIFFS,
  SKILL_TEST,
} from "@/lib/reports";

export const metadata: Metadata = { title: "Model card" };

const REPO = "https://github.com/raghavsingla2007/cpcoach/blob/main";

function ReportLink({ path, children }: { path: string; children: string }) {
  return (
    <a
      href={`${REPO}/${path}`}
      target="_blank"
      rel="noreferrer"
      className="font-mono text-xs text-primary underline-offset-4 hover:underline"
    >
      {children}
    </a>
  );
}

export default function ModelPage() {
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader />
      <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-12 px-4 py-12 sm:px-6 sm:py-16">
        <header>
          <p className="eyebrow">{"// model card"}</p>
          <h1 className="mt-3 text-4xl font-bold sm:text-5xl">How the recommender does, honestly</h1>
          <Card className="mt-8 flex flex-col gap-3 p-6 text-sm leading-relaxed">
            <p className="text-base font-semibold">The short version</p>
            <ul className="list-disc space-y-2 pl-5 text-muted-foreground">
              <li>
                <span className="text-foreground">
                  The LightGBM ranker statistically ties a one-line baseline.
                </span>{" "}
                Against B3, which ranks recent contests&apos; problems by their solves per day,
                LTR gains Δ NDCG@10 <Ci e={{ mean: 0.003, lo: -0.0002, hi: 0.0062 }} signed /> on
                the test split: the 95% CI includes zero.
              </li>
              <li>
                <span className="text-foreground">It mostly learned contest recency.</span> Days
                since the problem&apos;s contest carries {formatPct(FEATURE_IMPORTANCE[0].share)} of
                the model&apos;s gain, and removing every skill-model feature changes NDCG@10 by{" "}
                <Ci e={{ mean: 0.0009, lo: -0.0016, hi: 0.0033 }} signed /> (no detectable effect).
                People practise what is new.
              </li>
              <li>
                <span className="text-foreground">It clears the shipping gate</span> against the
                B2 heuristic by a wide margin, but B2 is a weak baseline, so that is a floor.
              </li>
              <li>
                <span className="text-foreground">The skill model is the solid part:</span> it
                predicts solves better than rating-only Elo (log loss 0.261 vs 0.289, AUC 0.733 vs
                0.703, both CIs clear of zero).
              </li>
              <li>
                <span className="text-foreground">The rating formula reproduces Codeforces</span>{" "}
                to a mean absolute error of {RATING_FORMULA.established.mae} points over{" "}
                {RATING_FORMULA.contests} recent rounds.
              </li>
            </ul>
            <p className="text-muted-foreground">
              Trained on {formatInt(DATASET.users)} sampled Codeforces users (
              {formatInt(DATASET.attemptsRated)} attempts on rated problems); queries are (user,
              date) pairs whose label is what the user chose to solve over the next 14 days. Full
              reports: <ReportLink path="ml/reports/eval.md">eval.md</ReportLink>,{" "}
              <ReportLink path="ml/reports/skill.md">skill.md</ReportLink>,{" "}
              <ReportLink path="ml/reports/rating_formula.md">rating_formula.md</ReportLink>.
            </p>
          </Card>
        </header>

        <ModelCardLive />

        <Block eyebrow="what it learned" title="Feature importance and ablation">
          <Card className="overflow-x-auto p-0">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th scope="col" className="px-4 py-2.5 font-medium">Feature (top 5 of 64)</th>
                  <th scope="col" className="px-4 py-2.5 text-right font-medium">Gain share</th>
                </tr>
              </thead>
              <tbody>
                {FEATURE_IMPORTANCE.map((f) => (
                  <tr key={f.feature} className="border-b last:border-0">
                    <th scope="row" className="px-4 py-2.5 text-left font-normal">
                      <span className="font-mono text-xs">{f.feature}</span>
                      <span className="block text-xs text-muted-foreground">{f.label}</span>
                    </th>
                    <td className="px-4 py-2.5">
                      <div className="flex items-center justify-end gap-3">
                        <div className="h-1.5 w-32 overflow-hidden rounded-full bg-muted" aria-hidden="true">
                          <div className="h-full rounded-full bg-primary" style={{ width: `${f.share * 100}%` }} />
                        </div>
                        <span className="w-12 text-right font-mono tabular">{formatPct(f.share, 1)}</span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <p className="text-sm text-muted-foreground">
            Validation picked the hyperparameters (8-point grid, early stopping); test was read
            once. On validation B3 already reaches NDCG@10 0.106 against 0.018 for B2 and 0.012
            for a random order, which is why B3 was added as the headline baseline before any test
            read (amendment logged in eval.md).
          </p>
        </Block>

        <Block eyebrow="skill model" title="Per-tag skill vs rating-only Elo">
          <p className="text-sm text-muted-foreground">
            Next-attempt prediction over the test period: {formatInt(SKILL_TEST.targets)} attempts
            from {formatInt(SKILL_TEST.users)} users, each predicted from data before it. 95% CIs
            resample users.
          </p>
          <Card className="overflow-x-auto p-0">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-xs text-muted-foreground">
                  <th scope="col" className="px-4 py-2.5 font-medium">Model</th>
                  <th scope="col" className="px-4 py-2.5 font-medium">Log loss ↓</th>
                  <th scope="col" className="px-4 py-2.5 font-medium">AUC ↑</th>
                  <th scope="col" className="px-4 py-2.5 font-medium">Brier ↓</th>
                </tr>
              </thead>
              <tbody>
                {SKILL_TEST.rows.map((r, i) => (
                  <tr key={r.model} className={i === 0 ? "border-b bg-primary/5" : "border-b last:border-0"}>
                    <th scope="row" className="px-4 py-2.5 text-left font-normal">
                      <span className="font-medium">{r.model}</span>
                      <span className="block text-xs text-muted-foreground">{r.note}</span>
                    </th>
                    <td className="px-4 py-2.5"><Ci e={r.logLoss} /></td>
                    <td className="px-4 py-2.5"><Ci e={r.auc} /></td>
                    <td className="px-4 py-2.5"><Ci e={r.brier} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
            {SKILL_DIFFS.map((d) => (
              <li key={d.vs}>
                vs {d.vs}: Δ log loss <Ci e={d.logLoss} signed />, Δ AUC <Ci e={d.auc} signed />.
              </li>
            ))}
          </ul>
        </Block>

        <Block eyebrow="contests" title="Rating formula accuracy">
          <Card className="grid gap-4 p-5 text-sm sm:grid-cols-3">
            <div>
              <p className="text-muted-foreground">Established (≥ 6 rated contests)</p>
              <p className="mt-1 font-display text-3xl font-bold">MAE {RATING_FORMULA.established.mae}</p>
              <p className="text-xs text-muted-foreground">
                {formatPct(RATING_FORMULA.established.exact, 1)} exact,{" "}
                {formatPct(RATING_FORMULA.established.within2, 1)} within ±2 ·{" "}
                {formatInt(RATING_FORMULA.established.changes)} changes
              </p>
            </div>
            <div>
              <p className="text-muted-foreground">New accounts (1–5 contests)</p>
              <p className="mt-1 font-display text-3xl font-bold">MAE {RATING_FORMULA.newAccounts.mae}</p>
              <p className="text-xs text-muted-foreground">
                {formatPct(RATING_FORMULA.newAccounts.exact, 1)} exact ·{" "}
                {formatInt(RATING_FORMULA.newAccounts.changes)} changes
              </p>
            </div>
            <div>
              <p className="text-muted-foreground">First rated contest</p>
              <p className="mt-1 font-display text-3xl font-bold">MAE {RATING_FORMULA.firstContest.mae}</p>
              <p className="text-xs text-muted-foreground">
                {formatPct(RATING_FORMULA.firstContest.exact, 1)} exact ·{" "}
                {formatInt(RATING_FORMULA.firstContest.changes)} changes
              </p>
            </div>
          </Card>
          <p className="text-sm text-muted-foreground">
            Recomputed from every participant&apos;s rank and old rating in the{" "}
            {RATING_FORMULA.contests} most recent rated rounds and compared with the published
            changes. One rule had to be found empirically: first-time participants are rated in a
            separate pool. With everyone in one pool, as in the published reference code, the MAE
            for established users is {RATING_FORMULA.publishedAllInPool.mae} (
            {formatPct(RATING_FORMULA.publishedAllInPool.exact, 1)} exact).
          </p>
        </Block>

        <Block eyebrow="caveats" title="Caveats">
          <Card className="p-5">
            <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-muted-foreground">
              {CAVEATS.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </Card>
        </Block>
      </main>
      <SiteFooter />
    </div>
  );
}
