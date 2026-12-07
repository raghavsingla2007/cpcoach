"use client";

import { useCallback, useSyncExternalStore } from "react";

export type Theme = "dark" | "light";
export const THEME_STORAGE_KEY = "cpcoach-theme";
const THEME_EVENT = "cpcoach-theme-change";

/**
 * Runs in <head> before first paint, so there is no light flash. Dark is the default; a
 * saved choice wins. Kept as a string: it is inlined, not bundled.
 */
export const themeInitScript = `(function(){try{var t=localStorage.getItem("${THEME_STORAGE_KEY}");var d=t!=="light";var c=document.documentElement.classList;d?c.add("dark"):c.remove("dark")}catch(e){}})();`;

function read(): Theme {
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener(THEME_EVENT, onChange);
  window.addEventListener("storage", onChange);
  return () => {
    window.removeEventListener(THEME_EVENT, onChange);
    window.removeEventListener("storage", onChange);
  };
}

export function useTheme(): { theme: Theme; setTheme: (t: Theme) => void } {
  const theme = useSyncExternalStore<Theme>(subscribe, read, () => "dark");
  const setTheme = useCallback((t: Theme) => {
    document.documentElement.classList.toggle("dark", t === "dark");
    try {
      localStorage.setItem(THEME_STORAGE_KEY, t);
    } catch {
      // private mode: the choice just isn't remembered
    }
    window.dispatchEvent(new Event(THEME_EVENT));
  }, []);
  return { theme, setTheme };
}
