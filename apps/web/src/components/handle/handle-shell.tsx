"use client";

import { AlertTriangle } from "lucide-react";
import Link from "next/link";
import { createContext, useContext, type ReactNode } from "react";

import { ProfileHeader, ProfileHeaderSkeleton } from "@/components/dashboard/profile-header";
import { HandleNav } from "@/components/handle/handle-nav";
import {
  ErrorState,
  SyncingFromCodeforces,
  WakingUp,
  describeError,
} from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useElapsed } from "@/hooks/use-elapsed";
import { isApiError } from "@/lib/api-client";
import { isNotSynced, useHandleSync, type HandleProfile } from "@/lib/queries";

/** After this long without an answer, assume the free Render instance is waking up. */
export const WAKING_AFTER_S = 4;

interface HandleContextValue {
  handle: string;
  profile: HandleProfile;
}

const HandleContext = createContext<HandleContextValue | null>(null);

/** The synced handle of the current `/u/[handle]/*` page (only inside `HandleShell`). */
export function useHandle(): HandleContextValue {
  const value = useContext(HandleContext);
  if (value === null) throw new Error("useHandle must be used inside <HandleShell>");
  return value;
}

function ShellSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true" aria-label="Loading">
      <ProfileHeaderSkeleton />
      <Skeleton className="h-9 w-80 max-w-full" />
      <Card className="p-5">
        <Skeleton className="h-4 w-32" />
        <Skeleton className="mt-4 h-72 w-full" />
      </Card>
    </div>
  );
}

/**
 * Shared frame of every handle page (dashboard, today, skills, contests): makes sure the handle
 * is synced (first visit: "Syncing from Codeforces…"; cold API: "Waking up the server…"), then
 * renders the profile header, the tab bar and the page. It lives in the `[handle]` layout, so
 * switching tabs keeps the sync state and never syncs twice.
 */
export function HandleShell({ handle, children }: { handle: string; children: ReactNode }) {
  const { profile, sync } = useHandleSync(handle);
  const failure = profile.failureReason;
  const slowStart = useElapsed(profile.isPending);
  const syncElapsed = useElapsed(sync.isPending);
  const waking =
    profile.isPending &&
    (slowStart >= WAKING_AFTER_S || (isApiError(failure) && failure.kind === "unreachable"));

  if (profile.data === undefined) {
    if (profile.isPending) return waking ? <WakingUp elapsedS={slowStart} /> : <ShellSkeleton />;
    if (isNotSynced(profile.error)) {
      if (sync.isError) {
        return (
          <ErrorState
            error={sync.error}
            handle={handle}
            onRetry={() => sync.mutate()}
            action={
              <Button variant="outline" asChild>
                <Link href="/">Try another handle</Link>
              </Button>
            }
          />
        );
      }
      return <SyncingFromCodeforces handle={handle} elapsedS={syncElapsed} />;
    }
    return <ErrorState error={profile.error} handle={handle} onRetry={() => profile.refetch()} />;
  }

  const data = profile.data;
  return (
    <HandleContext.Provider value={{ handle, profile: data }}>
      <div className="flex flex-col gap-6">
        <ProfileHeader profile={data} syncing={sync.isPending} onRefresh={() => sync.mutate()} />
        <HandleNav handle={handle} />
        {sync.isError ? (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-lg border border-bad/30 bg-bad/5 px-4 py-3 text-sm"
          >
            <AlertTriangle className="mt-0.5 size-4 shrink-0 text-bad" aria-hidden="true" />
            <p>
              <span className="font-medium">{describeError(sync.error, handle).title}.</span>{" "}
              <span className="text-muted-foreground">
                Showing data from the last successful sync.
              </span>
            </p>
          </div>
        ) : null}
        {children}
      </div>
    </HandleContext.Provider>
  );
}
