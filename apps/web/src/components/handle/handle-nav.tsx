"use client";

import { CalendarRange, Gauge, LayoutDashboard, ListChecks } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

interface Tab {
  segment: string;
  label: string;
  icon: ReactNode;
}

const TABS: Tab[] = [
  { segment: "", label: "Dashboard", icon: <LayoutDashboard /> },
  { segment: "today", label: "Today", icon: <ListChecks /> },
  { segment: "skills", label: "Skills", icon: <Gauge /> },
  { segment: "contests", label: "Contests", icon: <CalendarRange /> },
];

export function HandleNav({ handle }: { handle: string }) {
  const pathname = usePathname();
  const base = `/u/${encodeURIComponent(handle)}`;
  // The last path segment after /u/<handle> ("" on the dashboard).
  const current = decodeURIComponent(pathname).split("/").slice(3).join("/");
  return (
    <nav aria-label="Handle pages" className="-mx-1 overflow-x-auto">
      <ul className="flex w-max gap-1 rounded-lg border bg-card/60 p-1 backdrop-blur-sm">
        {TABS.map((tab) => {
          const active = current === tab.segment;
          return (
            <li key={tab.segment}>
              <Link
                href={tab.segment ? `${base}/${tab.segment}` : base}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "inline-flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm transition-colors sm:px-3 [&_svg]:size-4 max-sm:[&_svg]:hidden",
                  active
                    ? "bg-secondary font-medium text-foreground"
                    : "text-muted-foreground hover:bg-muted hover:text-foreground",
                )}
              >
                {tab.icon}
                {tab.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
