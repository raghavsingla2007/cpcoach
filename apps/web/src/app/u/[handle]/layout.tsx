import Link from "next/link";
import type { ReactNode } from "react";

import { HandleShell } from "@/components/handle/handle-shell";
import { HandleSearch } from "@/components/handle-search";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { decodeHandleParam, isValidHandle } from "@/lib/handle";

export default async function HandleLayout({
  children,
  params,
}: {
  children: ReactNode;
  params: Promise<{ handle: string }>;
}) {
  const handle = decodeHandleParam((await params).handle);
  return (
    <div className="flex min-h-dvh flex-col">
      <SiteHeader>
        <HandleSearch size="sm" className="hidden w-56 md:block" />
      </SiteHeader>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10">
        {isValidHandle(handle) ? (
          // Keyed by handle: navigating between handles starts from a clean state; switching
          // tabs of the same handle keeps it (the layout is shared).
          <HandleShell key={handle.toLowerCase()} handle={handle}>
            {children}
          </HandleShell>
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
