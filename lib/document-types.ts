export type DocumentType = "narrative" | "web_page" | "analytical";

export const DEFAULT_DOCUMENT_TYPE: DocumentType = "narrative";

export const DOCUMENT_TYPE_OPTIONS: readonly DocumentType[] = [
  "narrative",
  "web_page",
  "analytical",
] as const;

export const DOCUMENT_TYPE_PRESETS = {
  narrative: { label: "Narrative", tokens: 128, overlap: 32 },
  web_page: { label: "Web Page", tokens: 256, overlap: 64 },
  analytical: { label: "Analytical", tokens: 512, overlap: 128 },
} as const;

const DOCUMENT_TYPE_ALIASES: Record<string, DocumentType> = {
  narrative: "narrative",
  fiction: "narrative",
  web_page: "web_page",
  webpage: "web_page",
  "web-page": "web_page",
  "web page": "web_page",
  analytical: "analytical",
  nonfiction: "analytical",
  "non-fiction": "analytical",
  non_fiction: "analytical",
  "non fiction": "analytical",
};

export function normalizeDocumentType(value: unknown): DocumentType {
  if (value === null || value === undefined) {
    return DEFAULT_DOCUMENT_TYPE;
  }
  if (typeof value !== "string") {
    throw new Error("Document type must be 'narrative', 'web_page', or 'analytical'.");
  }
  const cleaned = value.trim().toLowerCase();
  if (!cleaned || cleaned === "unspecified") {
    return DEFAULT_DOCUMENT_TYPE;
  }
  const resolved = DOCUMENT_TYPE_ALIASES[cleaned];
  if (resolved) {
    return resolved;
  }
  throw new Error(
    `Unsupported document type '${value}'. Expected 'narrative', 'web_page', or 'analytical'.`,
  );
}

export function chunkWindowSummary(selection: DocumentType = DEFAULT_DOCUMENT_TYPE): string {
  const preset = DOCUMENT_TYPE_PRESETS[selection];
  return `${preset.label} · ${preset.tokens} tokens · 25% overlap`;
}

export function parseDocumentTypesFromForm(
  form: FormData,
  fileCount: number,
): DocumentType[] {
  const entries = form.getAll("document_types");
  if (entries.length === 0) {
    return Array.from({ length: fileCount }, () => DEFAULT_DOCUMENT_TYPE);
  }

  let rawItems: unknown[];
  if (
    entries.length === 1 &&
    typeof entries[0] === "string" &&
    entries[0].trimStart().startsWith("[")
  ) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(entries[0]);
    } catch {
      throw new Error("Invalid document_types JSON payload.");
    }
    if (!Array.isArray(parsed)) {
      throw new Error("document_types payload must be an array.");
    }
    rawItems = parsed;
  } else {
    rawItems = entries;
  }

  if (rawItems.length !== fileCount) {
    throw new Error(
      `document_types count (${rawItems.length}) must match uploaded file count (${fileCount}).`,
    );
  }

  return rawItems.map((item) => normalizeDocumentType(item));
}
