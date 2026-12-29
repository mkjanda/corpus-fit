import { NextResponse } from "next/server";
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
  if (files.length === 0) {
    return NextResponse.json(
      { error: "Upload at least one document before training." },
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
    files,
    documentTypes,
    chunkSizes,
  });

  return proxyTrainingJob({
    request,
    path: "/collections/build",
    body: outbound,
    sessionId,
    newSession: !existing,
    failureLabel: "Training",
  });
}
