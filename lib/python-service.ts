import type { DocumentTypeSelection } from "./document-types";

const DEFAULT_PYTHON_URL = "http://127.0.0.1:8000";

export function pythonServiceUrl(): string {
  return process.env.PYTHON_SERVICE_URL || DEFAULT_PYTHON_URL;
}

export function buildCollectionFormData(params: {
  sessionId: string;
  files: readonly File[];
  documentTypes: readonly DocumentTypeSelection[];
  corpusId?: number;
}): FormData {
  if (params.documentTypes.length !== params.files.length) {
    throw new Error("documentTypes length must match files length.");
  }
  const outbound = new FormData();
  outbound.append("session_id", params.sessionId);
  if (params.corpusId !== undefined) {
    outbound.append("corpus_id", String(params.corpusId));
  }
  for (const file of params.files) {
    outbound.append("files", file, file.name);
  }
  outbound.append("document_types", JSON.stringify(params.documentTypes));
  return outbound;
}

export async function pythonFetch(
  path: string,
  init?: RequestInit,
): Promise<Response> {
  const url = `${pythonServiceUrl()}${path}`;
  const headers = new Headers(init?.headers);
  const isForm = typeof FormData !== "undefined" && init?.body instanceof FormData;
  if (!isForm && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  return fetch(url, {
    ...init,
    headers,
    cache: "no-store",
  });
}
