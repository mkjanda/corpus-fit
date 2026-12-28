import { NextResponse } from "next/server";
import {
  BRITANNICA_CORPUS_LABEL,
  isProtectedCorpusId,
} from "@/lib/corpus-sources";
import { CORPUS_COOKIE } from "@/lib/session-cookies";
import { sessionCookieOptions } from "@/lib/session";

export async function POST(request: Request) {
  const body = (await request.json().catch(() => ({}))) as { corpusId?: number };
  const corpusId = Number(body.corpusId);
  if (!Number.isInteger(corpusId) || corpusId < 1) {
    return NextResponse.json({ error: "corpusId is required." }, { status: 400 });
  }
  if (isProtectedCorpusId(corpusId)) {
    return NextResponse.json(
      {
        error: `Corpus #${corpusId} (${BRITANNICA_CORPUS_LABEL}) is read-only and cannot be claimed as a user collection.`,
      },
      { status: 403 },
    );
  }
  const response = NextResponse.json({ ok: true, corpusId });
  response.cookies.set(CORPUS_COOKIE, String(corpusId), sessionCookieOptions());
  return response;
}

export async function DELETE() {
  const response = NextResponse.json({ ok: true });
  response.cookies.set(CORPUS_COOKIE, "", { ...sessionCookieOptions(), maxAge: 0 });
  return response;
}
