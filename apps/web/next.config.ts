import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // The app is a static shell + client-side fetching straight to the API (PLAN.md §1), so it
  // needs no server runtime beyond what Vercel's static hosting gives.
};

export default nextConfig;
