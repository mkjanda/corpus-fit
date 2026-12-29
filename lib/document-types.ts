export type DocumentType = "narrative" | "web_page" | "analytical";

export const DEFAULT_DOCUMENT_TYPE: DocumentType = "narrative";

export const DOCUMENT_TYPE_OPTIONS: readonly DocumentType[] = [
  "narrative",
  "web_page",
  "analytical",
] as const;

// Keep in sync with CHUNK_SIZES in services/python/corpusfit/chunk.py.
export const CHUNK_SIZE_OPTIONS = [128, 512] as const;

export type ChunkSize = (typeof CHUNK_SIZE_OPTIONS)[number];

export const DEFAULT_CHUNK_SIZE: ChunkSize = 128;

export const CHUNK_SIZE_NOTE = "512-token chunks work better with large, analytical works.";

export const DOCUMENT_TYPE_PRESETS = {
  narrative: { label: "Narrative", tokens: DEFAULT_CHUNK_SIZE, overlap: 32 },
  web_page: { label: "Web Page", tokens: DEFAULT_CHUNK_SIZE, overlap: 32 },
  analytical: { label: "Analytical", tokens: DEFAULT_CHUNK_SIZE, overlap: 32 },
} as const;

export function chunkOverlap(size: ChunkSize): number {
  return size / 4;
}

export function normalizeChunkSize(value: unknown): ChunkSize {
  const candidate = typeof value === "string" && value.trim() ? Number(value.trim()) : value;
  const size = CHUNK_SIZE_OPTIONS.find((option) => option === candidate);
  if (size === undefined) {
    throw new Error(`Chunk size must be ${CHUNK_SIZE_OPTIONS.join(" or ")} tokens.`);
  }
  return size;
}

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

export function chunkWindowSummary(
  selection: DocumentType = DEFAULT_DOCUMENT_TYPE,
  size: ChunkSize = DOCUMENT_TYPE_PRESETS[selection].tokens,
): string {
  const preset = DOCUMENT_TYPE_PRESETS[selection];
  return `${preset.label} · ${size} tokens · 25% overlap`;
}

/** Parse per-file chunk sizes; omitted sizes use each document type's preset. */
export function parseChunkSizesFromForm(
  form: FormData,
  documentTypes: readonly DocumentType[],
): ChunkSize[] {
  const defaults = documentTypes.map((type) => DOCUMENT_TYPE_PRESETS[type].tokens);
  const entries = form.getAll("chunk_sizes");
  if (entries.length === 0) {
    return defaults;
  }
  let rawItems: unknown[] = entries;
  if (entries.length === 1 && typeof entries[0] === "string" && entries[0].trimStart().startsWith("[")) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(entries[0]);
    } catch {
      throw new Error("Invalid chunk_sizes JSON payload.");
    }
    if (!Array.isArray(parsed)) {
      throw new Error("chunk_sizes payload must be an array.");
    }
    rawItems = parsed;
  }
  if (rawItems.length !== documentTypes.length) {
    throw new Error(
      `chunk_sizes count (${rawItems.length}) must match uploaded file count (${documentTypes.length}).`,
    );
  }
  return rawItems.map((item, index) => (item === null ? defaults[index] : normalizeChunkSize(item)));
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
