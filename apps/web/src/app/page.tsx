import { ApiStatus } from "@/components/api-status";
import { ThemeToggle } from "@/components/theme-toggle";

// Placeholder until the landing page (roadmap task 17).
export default function Home() {
  return (
    <main className="mx-auto flex min-h-dvh max-w-3xl flex-col justify-center gap-4 px-6">
      <div className="flex items-center justify-between">
        <p className="eyebrow">{"// cpcoach"}</p>
        <ThemeToggle />
      </div>
      <h1 className="text-4xl font-bold">CPCoach</h1>
      <p className="text-muted-foreground">A Codeforces coach. The dashboard is on its way.</p>
      <ApiStatus />
    </main>
  );
}
