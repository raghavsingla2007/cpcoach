"use client";

import { ArrowRight, Target } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { Section } from "@/components/dashboard/dashboard";
import { useHandle } from "@/components/handle/handle-shell";
import { SkillBars, offsetVerdict } from "@/components/skills/skill-bars";
import { SectionError } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { formatDelta, formatInt } from "@/lib/format";
import { useSkills, type TagSkill } from "@/lib/queries";
import { cn } from "@/lib/utils";

const WEAKEST = 5;
/** Tags with fewer attempts than this are listed at the bottom, collapsed. */
const MIN_ATTEMPTS = 1;

function WeakestCallout({ tags, handle }: { tags: TagSkill[]; handle: string }) {
  return (
    <Card className="border-bad/25 bg-bad/[0.04] p-5">
      <div className="flex items-center gap-2">
        <Target className="size-5 text-bad" aria-hidden="true" />
        <h2 className="font-display text-lg font-semibold">Weakest {tags.length}</h2>
      </div>
      <p className="mt-1 text-sm text-muted-foreground">
        The tags where your estimated skill sits furthest below your overall level.
        {tags.every((t) => offsetVerdict(t) !== "weaker")
          ? " None of them is clearly below it yet: the model needs recent attempts that " +
            "sometimes fail. Old attempts fade (90-day scale), and solving nearly everything you " +
            "try tells it little, so the tags stay near your overall level with wide error bars."
          : null}
      </p>
      <ol className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
        {tags.map((t, i) => {
          const verdict = offsetVerdict(t);
          return (
            <li key={t.tag} className="rounded-lg border bg-card/70 px-3 py-2.5">
              <p className="flex items-baseline gap-2">
                <span className="font-mono text-xs text-muted-foreground">{i + 1}</span>
                <span className="truncate font-medium" title={t.tag}>
                  {t.tag}
                </span>
              </p>
              <p className="mt-1 font-mono text-sm tabular">
                <span className={verdict === "weaker" ? "text-bad" : "text-muted-foreground"}>
                  {formatDelta(Math.round(t.delta))}
                </span>
                <span className="text-muted-foreground"> ± {Math.round(t.delta_sigma ?? 0)}</span>
              </p>
              <p className="mt-0.5 text-xs text-muted-foreground">
                {verdict === "weaker" ? "clearly below" : "within the noise"} ·{" "}
                {formatInt(t.n_obs)} attempts
              </p>
            </li>
          );
        })}
      </ol>
      <Button variant="link" asChild className="mt-2 h-auto px-0">
        <Link href={`/u/${encodeURIComponent(handle)}/today`}>
          Today&apos;s problems target these <ArrowRight />
        </Link>
      </Button>
    </Card>
  );
}

export function SkillsView() {
  const { handle } = useHandle();
  const skills = useSkills(handle, true);
  const [showUntried, setShowUntried] = useState(false);

  if (skills.isError) {
    return <SectionError error={skills.error} onRetry={() => skills.refetch()} />;
  }
  if (!skills.data) {
    return (
      <div className="flex flex-col gap-6" aria-busy="true" aria-label="Loading skills">
        <Skeleton className="h-40 w-full rounded-xl" />
        <Skeleton className="h-[28rem] w-full rounded-xl" />
      </div>
    );
  }

  const data = skills.data;
  const overall = data.global_skill.theta;
  const tried = data.tags.filter((t) => t.n_obs >= MIN_ATTEMPTS); // weakest first (API order)
  const untried = data.tags.filter((t) => t.n_obs < MIN_ATTEMPTS);

  return (
    <div
      className={cn("flex flex-col gap-6 transition-opacity", skills.isPlaceholderData && "opacity-60")}
    >
      {tried.length > 0 ? <WeakestCallout tags={tried.slice(0, WEAKEST)} handle={handle} /> : null}

      <Section
        title="Skill by tag"
        description={
          <>
            Overall skill <span className="font-mono text-foreground">{Math.round(overall)}</span>{" "}
            ± {Math.round(data.global_skill.sigma)} (your rating
            {data.rating !== null ? ` ${data.rating}` : ": unrated, estimated from your solves"}{" "}
            plus how you do on rated problems). Bars show each tag&apos;s offset from it, with a ± 1
            sd whisker; red or green only when the whisker clears zero. Few attempts in a tag keep
            it near your overall level (shrinkage), with a wide whisker.
          </>
        }
      >
        {tried.length > 0 ? (
          <SkillBars tags={tried} overall={overall} />
        ) : (
          <p className="py-10 text-center text-sm text-muted-foreground">
            No attempts on rated problems yet — skills appear after the first few.
          </p>
        )}
        {untried.length > 0 ? (
          <div className="mt-4 text-sm text-muted-foreground">
            <button
              type="button"
              className="underline-offset-4 hover:text-foreground hover:underline"
              aria-expanded={showUntried}
              onClick={() => setShowUntried((v) => !v)}
            >
              {untried.length} tags with no attempts yet {showUntried ? "▴" : "▾"}
            </button>
            {showUntried ? (
              <p className="mt-2 font-mono text-xs">{untried.map((t) => t.tag).join(" · ")}</p>
            ) : null}
          </div>
        ) : null}
        <p className="mt-4 text-xs text-muted-foreground">
          Per-tag IRT with shrinkage and recency weighting (older attempts fade with a 90-day scale), refit after every
          sync. On held-out data it predicts solves better than rating-only Elo (log loss 0.261 vs
          0.289). <Link href="/model" className="text-primary underline-offset-4 hover:underline">Model card</Link>
        </p>
      </Section>
    </div>
  );
}
