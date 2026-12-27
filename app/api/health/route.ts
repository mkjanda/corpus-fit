import { NextResponse } from "next/server";
import { pingDatabase } from "@/lib/db";
import { pythonFetch } from "@/lib/python-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  let python = {
    reachable: false,
    detail: "unreachable",
    qwenReachable: false,
    database: { reachable: false, detail: "python service unreachable" },
  };
  try {
    const response = await pythonFetch("/health", { timeoutMs: 15_000 });
    if (response.ok) {
      const payload = (await response.json()) as {
        qwen_reachable?: boolean;
        database?: { reachable?: boolean; detail?: string };
      };
      python = {
        reachable: true,
        detail: "ok",
        qwenReachable: Boolean(payload.qwen_reachable),
        database: {
          reachable: Boolean(payload.database?.reachable),
          detail: payload.database?.detail || "unknown",
        },
      };
    } else {
      python = {
        ...python,
        reachable: false,
        detail: `HTTP ${response.status}`,
      };
    }
  } catch (error) {
    python = {
      ...python,
      reachable: false,
      detail: error instanceof Error ? error.message : "unreachable",
    };
  }

  const database = await pingDatabase();

  return NextResponse.json({
    ok: true,
    python,
    databaseConfigured: database.detail !== "DATABASE_URL is not set",
    database,
  });
}
