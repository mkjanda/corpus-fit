import { NextResponse } from "next/server";
import { listCorporaForSession } from "@/lib/db";
import { readSessionId } from "@/lib/session";

export async function GET() {
  const sessionId = await readSessionId();
  const userCollections = sessionId
    ? await listCorporaForSession(sessionId).catch(() => [])
    : [];

  return NextResponse.json({
    collections: [
      {
        id: "britannica",
        name: "1911 Encyclopædia Britannica",
        kind: "default",
        ready: false,
        note: "Encoder and index are pre-built offline and are not stored in this repository.",
      },
      ...userCollections.map((row) => ({
        id: String(row.id),
        name: `Collection ${row.id}`,
        kind: "user",
        ready: false,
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
