"use client";

import { useEffect, useState } from "react";

/** Whole seconds since `active` last became true (0 while inactive). Ticks once a second. */
export function useElapsed(active: boolean): number {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (!active) return;
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 1000);
    return () => {
      window.clearInterval(id);
      setElapsed(0);
    };
  }, [active]);

  return active ? elapsed : 0;
}
