import type { Metadata } from "next";

import { TodayView } from "@/components/recommendations/today-view";
import { handlePageTitle } from "@/lib/handle";

export async function generateMetadata({
  params,
}: {
  params: Promise<{ handle: string }>;
}): Promise<Metadata> {
  return { title: handlePageTitle((await params).handle, "today") };
}

export default function TodayPage() {
  return <TodayView />;
}
