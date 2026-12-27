export type DocumentType = "fiction" | "nonfiction";
export type DocumentTypeSelection = DocumentType | null;

export const DOCUMENT_TYPE_PRESETS = {
  fiction: { label: "Fiction", tokens: 128, overlap: 32 },
  unspecified: { label: "Unspecified", tokens: 256, overlap: 64 },
  nonfiction: { label: "Nonfiction", tokens: 512, overlap: 128 },
} as const;

export function normalizeDocumentType(value: unknown): DocumentTypeSelection {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "string") {
    throw new Error("Document type must be 'fiction', 'nonfiction', or unspecified.");
  }
  const cleaned = value.trim().toLowerCase();
  if (!cleaned || cleaned === "unspecified") {
    return null;
  }
  if (cleaned === "fiction" || cleaned === "nonfiction") {
    return cleaned;
  }
  throw new Error(
    `Unsupported document type '${value}'. Expected 'fiction', 'nonfiction', or unspecified.`,
  );
}

export function toggleDocumentType(
  current: DocumentTypeSelection,
  clicked: DocumentType,
): DocumentTypeSelection {
  return current === clicked ? null : clicked;
}

export function chunkWindowSummary(selection: DocumentTypeSelection): string {
  const preset = selection ? DOCUMENT_TYPE_PRESETS[selection] : DOCUMENT_TYPE_PRESETS.unspecified;
  return selection
    ? `${preset.tokens} tokens · 25% overlap`
    : `Default · ${preset.tokens} tokens · 25% overlap`;
}

export function parseDocumentTypesFromForm(
  form: FormData,
  fileCount: number,
): DocumentTypeSelection[] {
  const entries = form.getAll("document_types");
  if (entries.length === 0) {
    return Array.from({ length: fileCount }, () => null);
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
