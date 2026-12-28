import type { NextConfig } from "next";
import { basePath } from "./lib/base-path";

const nextConfig: NextConfig = {
  basePath: basePath(),
  reactStrictMode: true,
  allowedDevOrigins: ["127.0.0.1"],
  serverExternalPackages: ["undici"],
  agentRules: false,
  experimental: {
    agentUpgrade: false,
  },
};

export default nextConfig;
