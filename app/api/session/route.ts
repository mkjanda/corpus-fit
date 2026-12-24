import { NextResponse } from "next/server";
import {
  SESSION_COOKIE,
  newSessionToken,
  readSessionId,
  sessionCookieOptions,
} from "@/lib/session";

export async function POST() {
  const existing = await readSessionId();
  const sessionId = existing || newSessionToken();
  const response = NextResponse.json({
    ok: true,
    sessionEstablished: true,
  });
  if (!existing) {
    response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
  }
  return response;
}

export async function GET() {
  const sessionId = await readSessionId();
  return NextResponse.json({
    ok: true,
    hasSession: Boolean(sessionId),
  });
}
