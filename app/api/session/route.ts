import { NextResponse } from "next/server";
import {
  SESSION_COOKIE,
  newSessionToken,
  readSessionId,
  sessionCookieOptions,
} from "@/lib/session";
import { CORPUS_COOKIE } from "@/lib/session-cookies";
import { handleSessionGet } from "@/lib/session-corpus";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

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

export async function GET(request: Request) {
  const state = await handleSessionGet(request);
  const response = NextResponse.json(state);
  if (state.corpus) {
    response.cookies.set(
      CORPUS_COOKIE,
      String(state.corpus.corpusId),
      sessionCookieOptions(),
    );
  } else if (state.hasSession) {
    response.cookies.set(CORPUS_COOKIE, "", {
      ...sessionCookieOptions(),
      maxAge: 0,
    });
  }
  return response;
}
