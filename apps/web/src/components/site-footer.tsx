import { ApiStatus } from "@/components/api-status";

export function SiteFooter() {
  return (
    <footer className="border-t">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>
          Data from the public{" "}
          <a
            className="underline underline-offset-2 hover:text-foreground"
            href="https://codeforces.com/apiHelp"
            target="_blank"
            rel="noreferrer"
          >
            Codeforces API
          </a>
          . Not affiliated with Codeforces. MIT licensed.
        </p>
        <ApiStatus />
      </div>
    </footer>
  );
}
