import { NextResponse } from "next/server";
import {
  BRITANNICA_CORPUS_LABEL,
  isProtectedCorpusId,
} from "@/lib/corpus-sources";
import { parseChunkSizesFromForm, parseDocumentTypesFromForm } from "@/lib/document-types";
import { UNSUPPORTED_FILE_MESSAGE, findUnsupportedFilenames } from "@/lib/limits";
import { buildCollectionFormData } from "@/lib/python-service";
import { newSessionToken, readSessionId } from "@/lib/session";
import { proxyTrainingJob } from "@/lib/train-proxy";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const existing = await readSessionId(request);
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
  let chunkSizes;
  try {
    documentTypes = parseDocumentTypesFromForm(form, files.length);
    chunkSizes = parseChunkSizesFromForm(form, documentTypes);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Invalid document types or chunk sizes." },
      { status: 400 },
    );
  }

  const outbound = buildCollectionFormData({
    sessionId,
    corpusId,
    files,
    documentTypes,
    chunkSizes,
  });

  return proxyTrainingJob({
    request,
    path: "/collections/increment",
    body: outbound,
    sessionId,
    newSession: !existing,
    failureLabel: "Incremental training",
  });
}
