"use client";

import { ArrowRight, Search } from "lucide-react";
import { useRouter } from "next/navigation";
import { useId, useState, type FormEvent } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { handleError, normalizeHandle } from "@/lib/handle";
import { cn } from "@/lib/utils";

export function HandleSearch({
  size = "lg",
  defaultValue = "",
  className,
  autoFocus = false,
}: {
  size?: "lg" | "sm";
  defaultValue?: string;
  className?: string;
  autoFocus?: boolean;
}) {
  const router = useRouter();
  const [value, setValue] = useState(defaultValue);
  const [error, setError] = useState<string | null>(null);
  const [touched, setTouched] = useState(false);
  const errorId = useId();
  const inputId = useId();

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const problem = handleError(value);
    setTouched(true);
    setError(problem);
    if (problem === null) router.push(`/u/${encodeURIComponent(normalizeHandle(value))}`);
  }

  const lg = size === "lg";
  return (
    <form onSubmit={submit} className={cn("w-full", className)} role="search" noValidate>
      <label htmlFor={inputId} className="sr-only">
        Codeforces handle
      </label>
      <div className={cn("relative flex items-center gap-2", lg && "gap-3")}>
        <div className="relative flex-1">
          <Search
            className={cn(
              "pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted-foreground",
              lg ? "size-5" : "size-4",
            )}
            aria-hidden="true"
          />
          <Input
            id={inputId}
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              if (touched) setError(handleError(e.target.value));
            }}
            placeholder={lg ? "Your Codeforces handle, e.g. tourist" : "Another handle…"}
            autoComplete="off"
            autoCapitalize="none"
            autoCorrect="off"
            spellCheck={false}
            maxLength={32}
            autoFocus={autoFocus}
            aria-invalid={error !== null}
            aria-describedby={error ? errorId : undefined}
            className={cn(
              "font-mono",
              lg ? "h-13 rounded-lg bg-card/80 pl-11 text-base md:text-lg" : "h-9 pl-9",
            )}
          />
        </div>
        <Button type="submit" size={lg ? "lg" : "sm"} className={cn(lg && "h-13 px-5")}>
          {lg ? "Analyse" : "Go"} <ArrowRight />
        </Button>
      </div>
      {error ? (
        <p id={errorId} className="mt-2 text-sm text-bad" role="alert">
          {error}
        </p>
      ) : null}
    </form>
  );
}
