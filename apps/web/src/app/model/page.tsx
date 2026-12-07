import type { Metadata } from "next";
import Link from "next/link";

import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { Card } from "@/components/ui/card";

export const metadata: Metadata = { title: "Model card" };

// Placeholder: the model card (data, splits, B1/B2/LTR with CIs) lands with roadmap task 32.
export default function ModelPage() {
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader />
      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-16 sm:px-6">
        <p className="eyebrow">{"// model card"}</p>
        <h1 className="mt-3 text-4xl font-bold">How the recommender is evaluated</h1>
        <Card className="mt-8 p-6 text-sm leading-relaxed text-muted-foreground">
          <p>
            The daily recommendations come from a LightGBM LambdaRank model trained on about 3,000
            Codeforces users. It is compared offline against a popularity baseline and a
            rating-heuristic baseline on a time-based split, with paired-bootstrap confidence
            intervals, and it only ships if it beats the heuristic on NDCG@10.
          </p>
          <p className="mt-4">
            The full card — data, split dates, results with confidence intervals and caveats — is
            published here once the model is trained. Meanwhile,{" "}
            <Link href="/" className="text-primary underline-offset-4 hover:underline">
              explore a handle&apos;s analytics
            </Link>
            .
          </p>
        </Card>
      </main>
      <SiteFooter />
    </div>
  );
}
