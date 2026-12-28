import { NextResponse } from "next/server";
import {
  BRITANNICA_CORPUS_ID,
  BRITANNICA_CORPUS_LABEL,
} from "@/lib/corpus-sources";
import { listCorporaForSession, pruneExpiredSessionCorpora } from "@/lib/db";
import { readSessionId } from "@/lib/session";

export async function GET() {
  const sessionId = await readSessionId();
  if (sessionId) {
    await pruneExpiredSessionCorpora().catch(() => []);
  }
  const userCollections = sessionId
    ? await listCorporaForSession(sessionId).catch(() => [])
    : [];

  return NextResponse.json({
    collections: [
      {
        id: "britannica",
        corpusId: BRITANNICA_CORPUS_ID,
        name: BRITANNICA_CORPUS_LABEL,
        kind: "preset",
        readonly: true,
        ready: true,
        note: "Pre-built read-only corpus (corpus #1). Encoder weights and index are loaded on the server.",
      },
      ...userCollections.map((row) => ({
        id: String(row.id),
        corpusId: row.id,
        name: `Collection ${row.id}`,
        kind: "user",
        readonly: false,
        ready: true,
      })),
    ],
  });
}

export async function POST() {
  return NextResponse.json(
    {
      error:
        "User-collection ingestion is not implemented in this skeleton. PDF, Word, text, and URL builds will enqueue a database-backed job.",
    },
    { status: 501 },
  );
}
