"use client";

import { useQuery } from "@tanstack/react-query";

import { apiGet, API_BASE_URL } from "@/lib/api-client";
import { cn } from "@/lib/utils";

/** A tiny live indicator; it also starts waking a sleeping Render instance early. */
export function ApiStatus({ className }: { className?: string }) {
  const health = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => apiGet("/api/v1/health", {}, { signal }),
    staleTime: 5 * 60_000,
  });

  const state = health.isPending ? "waking" : health.isError ? "down" : "up";
  const label = {
    waking: "Connecting to the API…",
    down: "API unreachable",
    up: `API online · ${health.data?.git_sha.slice(0, 7) ?? ""}`,
  }[state];

  return (
    <span
      className={cn("inline-flex items-center gap-2 font-mono text-xs text-muted-foreground", className)}
      title={API_BASE_URL}
      role="status"
    >
      <span
        aria-hidden="true"
        className={cn(
          "size-2 rounded-full",
          state === "up" && "bg-ok",
          state === "down" && "bg-bad",
          state === "waking" && "animate-pulse bg-primary",
        )}
      />
      {label}
    </span>
  );
}
