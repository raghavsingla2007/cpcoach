import { ArrowUpRight, Grid3x3, LineChart, ListChecks, Sigma } from "lucide-react";
import Link from "next/link";
import type { ReactNode } from "react";

import { HandleSearch } from "@/components/handle-search";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { Badge } from "@/components/ui/badge";
import { DEMO_HANDLES } from "@/lib/handle";

function Feature({
  icon,
  title,
  status,
  children,
}: {
  icon: ReactNode;
  title: string;
  status: "live" | "soon";
  children: ReactNode;
}) {
  return (
    <div className="rounded-xl border bg-card/60 p-5 backdrop-blur-sm">
      <div className="flex items-center justify-between">
        <span className="text-primary [&_svg]:size-5" aria-hidden="true">
          {icon}
        </span>
        {status === "live" ? (
          <Badge variant="ok">Live</Badge>
        ) : (
          <Badge variant="outline" className="text-muted-foreground">
            Coming soon
          </Badge>
        )}
      </div>
      <h3 className="mt-4 text-base font-semibold">{title}</h3>
      <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{children}</p>
    </div>
  );
}

export default function Home() {
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader />
      <main className="flex-1">
        <section className="mx-auto max-w-6xl px-4 pt-16 pb-14 sm:px-6 sm:pt-24 sm:pb-20">
          <p className="eyebrow">{"// a coach for codeforces"}</p>
          <h1 className="mt-4 max-w-3xl text-5xl leading-[1.02] font-extrabold sm:text-7xl">
            Train on what you <span className="text-primary">actually</span> miss.
          </h1>
          <p className="mt-6 max-w-2xl text-lg leading-relaxed text-muted-foreground">
            Enter a handle. CPCoach pulls the full submission history and shows where you solve,
            where you stall, and which contest problems are worth going back for.
          </p>

          <div className="mt-10 max-w-2xl">
            <HandleSearch size="lg" autoFocus />
            <div className="mt-4 flex flex-wrap items-center gap-2 text-sm">
              <span className="text-muted-foreground">Try a demo:</span>
              {DEMO_HANDLES.map((h) => (
                <Link
                  key={h}
                  href={`/u/${h}`}
                  className="rounded-md border bg-card/60 px-2.5 py-1 font-mono text-xs transition-colors hover:border-primary hover:text-primary"
                >
                  {h}
                </Link>
              ))}
              <Link
                href="/model"
                className="ml-auto inline-flex items-center gap-1 text-xs text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
              >
                How the recommender is evaluated <ArrowUpRight className="size-3" />
              </Link>
            </div>
          </div>
        </section>

        <section
          aria-labelledby="features"
          className="mx-auto max-w-6xl px-4 pb-20 sm:px-6"
        >
          <h2 id="features" className="eyebrow mb-4">
            {"// what you get"}
          </h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Feature icon={<Grid3x3 />} title="Tag × difficulty map" status="live">
              Solve rate for every tag at every rating band, so weak spots stop hiding in averages.
            </Feature>
            <Feature icon={<LineChart />} title="Rating & upsolving" status="live">
              Your rating over Codeforces&apos; rank bands, plus the contest problems you left on
              the table that are within reach.
            </Feature>
            <Feature icon={<Sigma />} title="Per-tag skill" status="live">
              An IRT model with shrinkage estimates your skill per tag, with honest error bars.
            </Feature>
            <Feature icon={<ListChecks />} title="Daily problems" status="live">
              Ten problems a day from a LightGBM ranker. Offline it beats a heuristic baseline
              and ties a strong contest-recency baseline (see the model card).
            </Feature>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
