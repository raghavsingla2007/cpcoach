"use client";

import { AlertTriangle, CloudOff, RefreshCw, Server, UserX } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { isApiError } from "@/lib/api-client";
import { cn } from "@/lib/utils";

// ----------------------------------------------------------------------------- error copy
export interface ErrorCopy {
  title: string;
  detail: string;
  icon: "user" | "offline" | "alert";
  retryable: boolean;
}

export function describeError(error: unknown, handle?: string): ErrorCopy {
  if (!isApiError(error)) {
    return {
      title: "Something went wrong",
      detail: "An unexpected error occurred in the page. Try again.",
      icon: "alert",
      retryable: true,
    };
  }
  const wait = error.retryAfterS !== null ? ` Try again in ${error.retryAfterS} s.` : "";
  switch (error.code) {
    case "handle_not_found":
      return {
        title: "No such Codeforces user",
        detail: `Codeforces has no account called “${handle ?? "this handle"}”. Check the spelling.`,
        icon: "user",
        retryable: false,
      };
    case "cf_unavailable":
      return {
        title: "Codeforces isn't responding",
        detail: `Codeforces is down or very slow right now, so we couldn't fetch fresh data.${wait}`,
        icon: "offline",
        retryable: true,
      };
    case "cf_busy":
      return {
        title: "Codeforces queue is full",
        detail: `We call Codeforces at most once every 2 seconds and many requests are waiting.${wait}`,
        icon: "offline",
        retryable: true,
      };
    case "rate_limited":
      return {
        title: "Slow down a little",
        detail: `Too many requests from your network.${wait || " Try again in a minute."}`,
        icon: "alert",
        retryable: true,
      };
    case "db_not_configured":
      return {
        title: "The API isn't fully configured",
        detail: "The server is up but has no database connection.",
        icon: "alert",
        retryable: false,
      };
    case "timeout":
    case "network":
    case "waking":
      return {
        title: "Can't reach the server",
        detail:
          "The API didn't answer. It may still be starting (free tier), or your connection dropped.",
        icon: "offline",
        retryable: true,
      };
    default:
      return {
        title: "Something went wrong",
        detail: error.message || "The request failed.",
        icon: "alert",
        retryable: error.transient,
      };
  }
}

const ICONS = { user: UserX, offline: CloudOff, alert: AlertTriangle };

// ----------------------------------------------------------------------------- full-page states
function StatePanel({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <Card className={cn("mx-auto w-full max-w-xl px-6 py-10 text-center sm:px-10", className)}>
      {children}
    </Card>
  );
}

function Progress({ value, label }: { value: number; label: string }) {
  return (
    <div
      className="mx-auto mt-6 h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-muted"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value)}
    >
      <div
        className="h-full rounded-full bg-primary transition-[width] duration-1000 ease-linear"
        style={{ width: `${value}%` }}
      />
    </div>
  );
}

/** Asymptotic progress: honest about not knowing the end, never "stuck" at 100%. */
function easedProgress(elapsedS: number, typicalS: number): number {
  return Math.min(95, 100 * (1 - Math.exp(-elapsedS / typicalS)));
}

export function WakingUp({ elapsedS }: { elapsedS: number }) {
  return (
    <StatePanel>
      <div role="status" aria-live="polite">
        <Server className="mx-auto size-10 animate-pulse text-primary" aria-hidden="true" />
        <h2 className="mt-4 text-2xl font-semibold">Waking up the server…</h2>
        <p className="mx-auto mt-3 max-w-md text-sm text-muted-foreground">
          CPCoach&apos;s API runs on a free Render instance that sleeps after 15 minutes without
          visitors. The first request takes about a minute; after that it&apos;s quick.
        </p>
        <Progress value={easedProgress(elapsedS, 30)} label="Server start-up progress" />
        <p className="eyebrow mt-3 tabular">{elapsedS} s · free tier, ~1 min</p>
      </div>
    </StatePanel>
  );
}

const SYNC_STEPS = [
  { at: 0, label: "Checking the handle" },
  { at: 3, label: "Downloading every submission" },
  { at: 8, label: "Fetching rating history" },
  { at: 11, label: "Rebuilding attempts and stats" },
];

export function SyncingFromCodeforces({ handle, elapsedS }: { handle: string; elapsedS: number }) {
  const current = SYNC_STEPS.reduce((acc, step, i) => (elapsedS >= step.at ? i : acc), 0);
  return (
    <StatePanel>
      <div role="status" aria-live="polite">
        <RefreshCw className="mx-auto size-9 animate-spin text-primary [animation-duration:2s]" aria-hidden="true" />
        <h2 className="mt-4 text-2xl font-semibold">Syncing from Codeforces…</h2>
        <p className="mx-auto mt-3 max-w-md text-sm text-muted-foreground">
          First visit for <span className="font-mono text-foreground">{handle}</span>. We pull the
          full history once (Codeforces allows one API call every 2 s), so this takes 10–20 s.
        </p>
        <ol className="mx-auto mt-6 max-w-xs space-y-2 text-left text-sm">
          {SYNC_STEPS.map((step, i) => (
            <li
              key={step.label}
              className={cn(
                "flex items-center gap-3",
                i < current && "text-muted-foreground line-through decoration-muted-foreground/40",
                i === current && "font-medium text-foreground",
                i > current && "text-muted-foreground/60",
              )}
            >
              <span
                aria-hidden="true"
                className={cn(
                  "size-2 rounded-full",
                  i < current && "bg-ok",
                  i === current && "animate-pulse bg-primary",
                  i > current && "bg-muted-foreground/30",
                )}
              />
              {step.label}
            </li>
          ))}
        </ol>
        <p className="eyebrow mt-5 tabular">{elapsedS} s</p>
      </div>
    </StatePanel>
  );
}

export function ErrorState({
  error,
  handle,
  onRetry,
  action,
}: {
  error: unknown;
  handle?: string;
  onRetry?: () => void;
  action?: ReactNode;
}) {
  const copy = describeError(error, handle);
  const Icon = ICONS[copy.icon];
  return (
    <StatePanel>
      <div role="alert">
        <Icon className="mx-auto size-10 text-bad" aria-hidden="true" />
        <h2 className="mt-4 text-2xl font-semibold">{copy.title}</h2>
        <p className="mx-auto mt-3 max-w-md text-sm text-muted-foreground">{copy.detail}</p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          {copy.retryable && onRetry ? (
            <Button onClick={onRetry}>
              <RefreshCw /> Try again
            </Button>
          ) : null}
          {action}
        </div>
      </div>
    </StatePanel>
  );
}

/** Compact error for one card; the rest of the page keeps working. */
export function SectionError({
  error,
  onRetry,
  className,
}: {
  error: unknown;
  onRetry?: () => void;
  className?: string;
}) {
  const copy = describeError(error);
  return (
    <div
      role="alert"
      className={cn(
        "flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed p-6 text-center",
        className,
      )}
    >
      <AlertTriangle className="size-5 text-bad" aria-hidden="true" />
      <p className="text-sm font-medium">{copy.title}</p>
      <p className="max-w-sm text-xs text-muted-foreground">{copy.detail}</p>
      {onRetry && copy.retryable ? (
        <Button size="sm" variant="outline" onClick={onRetry} className="mt-1">
          <RefreshCw /> Retry
        </Button>
      ) : null}
    </div>
  );
}
