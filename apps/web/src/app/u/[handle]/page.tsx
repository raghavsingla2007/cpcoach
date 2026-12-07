import type { Metadata } from "next";

import { Dashboard } from "@/components/dashboard/dashboard";
import { handlePageTitle } from "@/lib/handle";

export async function generateMetadata({
  params,
}: {
  params: Promise<{ handle: string }>;
}): Promise<Metadata> {
  return { title: handlePageTitle((await params).handle) };
}

export default function HandlePage() {
  return <Dashboard />;
}
