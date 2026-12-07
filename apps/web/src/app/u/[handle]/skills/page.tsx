import type { Metadata } from "next";

import { SkillsView } from "@/components/skills/skills-view";
import { handlePageTitle } from "@/lib/handle";

export async function generateMetadata({
  params,
}: {
  params: Promise<{ handle: string }>;
}): Promise<Metadata> {
  return { title: handlePageTitle((await params).handle, "skills") };
}

export default function SkillsPage() {
  return <SkillsView />;
}
