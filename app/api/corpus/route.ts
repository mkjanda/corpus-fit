import { NextResponse } from "next/server";
import { BRITANNICA_CORPUS_LABEL, isProtectedCorpusId } from "@/lib/corpus-sources";
import { toPageUsage } from "@/lib/limits";
import { identityHeaders, pythonUnreachable } from "@/lib/page-usage";
import { pythonFetch } from "@/lib/python-service";
import { readSessionId, sessionCookieOptions } from "@/lib/session";
import { CORPUS_COOKIE } from "@/lib/session-cookies";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Clear the caller's corpus. Consumed pages are kept. */
export async function DELETE(request: Request) {
  const body = (await request.json().catch(() => ({}))) as { corpusId?: unknown };
  const corpusId = Number(body.corpusId);
  if (!Number.isInteger(corpusId) || corpusId < 1) {
    return NextResponse.json({ error: "corpusId is required." }, { status: 400 });
  }
  if (isProtectedCorpusId(corpusId)) {
    return NextResponse.json(
      { error: `Corpus #${corpusId} (${BRITANNICA_CORPUS_LABEL}) is read-only and cannot be cleared.` },
      { status: 403 },
    );
  }
  const sessionId = await readSessionId(request);
  if (!sessionId) {
    return NextResponse.json({ error: "There is no corpus to clear." }, { status: 403 });
  }

  try {
    const response = await pythonFetch("/collections/clear", {
      method: "POST",
      headers: identityHeaders(request, sessionId),
      body: JSON.stringify({ session_id: sessionId, corpus_id: corpusId }),
    });
    const payload = (await response.json().catch(() => ({}))) as {
      detail?: string;
      cleared?: number[];
      usage?: unknown;
    };
    if (!response.ok) {
      return NextResponse.json(
        {
          error:
            typeof payload.detail === "string"
              ? payload.detail
              : `Clearing the corpus failed with HTTP ${response.status}.`,
        },
        { status: response.status },
      );
    }
    const result = NextResponse.json({
      ok: true,
      cleared: payload.cleared || [],
      usage: toPageUsage(payload.usage),
    });
    result.cookies.set(CORPUS_COOKIE, "", { ...sessionCookieOptions(), maxAge: 0 });
    return result;
  } catch (error) {
    return pythonUnreachable(error);
  }
}
