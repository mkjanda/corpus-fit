import { NextResponse } from "next/server";
import {
  BRITANNICA_CORPUS_LABEL,
  isProtectedCorpusId,
} from "@/lib/corpus-sources";
import { parseDocumentTypesFromForm } from "@/lib/document-types";
import { UNSUPPORTED_FILE_MESSAGE, findUnsupportedFilenames } from "@/lib/limits";
import { buildCollectionFormData, pythonFetch } from "@/lib/python-service";
import {
  SESSION_COOKIE,
  newSessionToken,
  readSessionId,
  sessionCookieOptions,
} from "@/lib/session";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const existing = await readSessionId();
  const sessionId = existing || newSessionToken();
  const form = await request.formData();
  const files = form.getAll("files").filter((item): item is File => item instanceof File);
  const corpusId = Number(form.get("corpusId"));
  if (!Number.isInteger(corpusId) || corpusId < 1) {
    return NextResponse.json(
      { error: "Train a collection before adding documents." },
      { status: 400 },
    );
  }
  if (isProtectedCorpusId(corpusId)) {
    return NextResponse.json(
      {
        error: `Corpus #${corpusId} (${BRITANNICA_CORPUS_LABEL}) is read-only and cannot be modified.`,
      },
      { status: 403 },
    );
  }
  if (files.length === 0) {
    return NextResponse.json(
      { error: "Upload at least one new document before incremental training." },
      { status: 400 },
    );
  }
  const unsupported = findUnsupportedFilenames(files);
  if (unsupported.length > 0) {
    return NextResponse.json(
      { error: `Unsupported file type (${unsupported.join(", ")}). ${UNSUPPORTED_FILE_MESSAGE}` },
      { status: 400 },
    );
  }

  let documentTypes;
  try {
    documentTypes = parseDocumentTypesFromForm(form, files.length);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Invalid document types." },
      { status: 400 },
    );
  }

  const outbound = buildCollectionFormData({
    sessionId,
    corpusId,
    files,
    documentTypes,
  });

  let pythonResponse: Response;
  try {
    pythonResponse = await pythonFetch("/collections/increment", {
      method: "POST",
      body: outbound,
    });
  } catch (error) {
    const response = NextResponse.json(
      {
        error:
          error instanceof Error
            ? `Python service is not reachable: ${error.message}`
            : "Python service is not reachable. Start it to train a collection.",
      },
      { status: 503 },
    );
    if (!existing) {
      response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
    }
    return response;
  }

  if (!pythonResponse.ok || !pythonResponse.body) {
    const payload = await pythonResponse.json().catch(() => ({}));
    const response = NextResponse.json(
      {
        error:
          (payload as { detail?: string }).detail ||
          `Incremental training failed with HTTP ${pythonResponse.status}.`,
      },
      { status: pythonResponse.status || 502 },
    );
    if (!existing) {
      response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
    }
    return response;
  }

  const response = new NextResponse(pythonResponse.body, {
    status: 200,
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-cache, no-store",
      "X-Accel-Buffering": "no",
    },
  });
  if (!existing) {
    response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
  }
  return response;
}
