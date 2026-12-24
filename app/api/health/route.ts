import { NextResponse } from "next/server";
import { isDatabaseConfigured } from "@/lib/db";
import { pythonFetch } from "@/lib/python-service";

export async function GET() {
  let python = { reachable: false, detail: "unreachable" };
  try {
    const response = await pythonFetch("/health");
    if (response.ok) {
      python = { reachable: true, detail: "ok" };
    } else {
      python = { reachable: false, detail: `HTTP ${response.status}` };
    }
  } catch (error) {
    python = {
      reachable: false,
      detail: error instanceof Error ? error.message : "unreachable",
    };
  }

  return NextResponse.json({
    ok: true,
    python,
    databaseConfigured: isDatabaseConfigured(),
  });
}
