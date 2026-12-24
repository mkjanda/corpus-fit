import { NextResponse } from "next/server";
import { readQuota } from "@/lib/quota-store";
import {
  SESSION_COOKIE,
  newSessionToken,
  readSessionId,
  sessionCookieOptions,
} from "@/lib/session";

export async function GET() {
  const existing = await readSessionId();
  const sessionId = existing || newSessionToken();
  const quota = await readQuota(sessionId);
  const response = NextResponse.json({ ok: true, ...quota });
  if (!existing) {
    response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
  }
  return response;
}
