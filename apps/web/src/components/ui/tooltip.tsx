import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

/**
 * CSS-only tooltip (no extra dependency): shown on hover and on keyboard focus of the trigger.
 * The trigger is focusable and described by the tooltip text for screen readers.
 */
export function Tooltip({
  id,
  content,
  children,
  className,
  side = "top",
}: {
  id: string;
  content: ReactNode;
  children: ReactNode;
  className?: string;
  side?: "top" | "bottom";
}) {
  return (
    <span className={cn("group/tip relative inline-flex", className)}>
      <span
        tabIndex={0}
        aria-describedby={id}
        className="inline-flex cursor-help rounded-md outline-offset-2"
      >
        {children}
      </span>
      <span
        role="tooltip"
        id={id}
        className={cn(
          "pointer-events-none invisible absolute left-1/2 z-30 w-max max-w-64 -translate-x-1/2 rounded-lg border bg-card px-3 py-2 text-left text-xs font-normal text-card-foreground opacity-0 shadow-lg transition-opacity",
          "group-hover/tip:visible group-hover/tip:opacity-100 group-focus-within/tip:visible group-focus-within/tip:opacity-100",
          side === "top" ? "bottom-full mb-2" : "top-full mt-2",
        )}
      >
        {content}
      </span>
    </span>
  );
}
