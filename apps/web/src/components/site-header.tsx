import Link from "next/link";
import type { ReactNode } from "react";

import { ThemeToggle } from "@/components/theme-toggle";

export function Logo() {
  return (
    <Link href="/" className="group inline-flex items-center gap-2" aria-label="CPCoach home">
      <svg viewBox="0 0 32 32" className="size-7" aria-hidden="true">
        <rect width="32" height="32" rx="7" className="fill-foreground" />
        <path
          d="M8 21V11M14 21v-6M20 21V8"
          className="stroke-primary"
          strokeWidth="3"
          strokeLinecap="round"
        />
        <circle cx="25" cy="20" r="2.4" className="fill-ok" />
      </svg>
      <span className="font-display text-lg font-bold tracking-tight">
        CP<span className="text-primary">Coach</span>
      </span>
    </Link>
  );
}

export function SiteHeader({ children }: { children?: ReactNode }) {
  return (
    <header className="sticky top-0 z-30 border-b bg-background/80 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-3 px-4 sm:px-6">
        <Logo />
        <div className="ml-auto flex min-w-0 items-center gap-1 sm:gap-2">
          {children}
          <Link
            href="/model"
            className="hidden rounded-md px-3 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground sm:inline-block"
          >
            Model card
          </Link>
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
