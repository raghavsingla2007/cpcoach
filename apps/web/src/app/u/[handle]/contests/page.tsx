import type { Metadata } from "next";

import { ContestsView } from "@/components/contests/contests-view";
import { handlePageTitle } from "@/lib/handle";

export async function generateMetadata({
  params,
}: {
  params: Promise<{ handle: string }>;
}): Promise<Metadata> {
  return { title: handlePageTitle((await params).handle, "contests") };
}

export default function ContestsPage() {
  return <ContestsView />;
}
