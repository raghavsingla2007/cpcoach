import type { Metadata } from "next";
import Link from "next/link";

import { Dashboard } from "@/components/dashboard/dashboard";
import { HandleSearch } from "@/components/handle-search";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { isValidHandle } from "@/lib/handle";

type Params = Promise<{ handle: string }>;

function decode(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  const handle = decode((await params).handle);
  return { title: isValidHandle(handle) ? handle : "Invalid handle" };
}

export default async function HandlePage({ params }: { params: Params }) {
  const handle = decode((await params).handle);
  const valid = isValidHandle(handle);
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader>
        <HandleSearch size="sm" className="hidden w-56 md:block" />
      </SiteHeader>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10">
        {valid ? (
          // Keyed by handle: navigating between handles starts from a clean state.
          <Dashboard key={handle.toLowerCase()} handle={handle} />
        ) : (
          <Card className="mx-auto max-w-xl px-6 py-10 text-center">
            <h1 className="text-2xl font-semibold">That isn&apos;t a Codeforces handle</h1>
            <p className="mt-3 text-sm text-muted-foreground">
              Handles are 3–24 characters: letters, digits, “_”, “.” and “-”.
            </p>
            <HandleSearch size="sm" className="mx-auto mt-6 max-w-sm" />
            <Button variant="link" asChild className="mt-2">
              <Link href="/">Back to the start</Link>
            </Button>
          </Card>
        )}
      </main>
      <SiteFooter />
    </div>
  );
}
