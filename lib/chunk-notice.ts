import { CHUNK_SIZE_OPTIONS, DOCUMENT_TYPE_PRESETS, chunkOverlap, type ChunkSize, type DocumentType } from "./document-types";

export const DEFAULT_PCA_CHUNK_THRESHOLD = 10_000;
export const PCA_CANDIDATE_LIMIT = 200;
const CHARS_PER_PAGE = 3000;
const CHARS_PER_TOKEN = 4;

export type ChunkCounts = Record<ChunkSize, number>;

export type ChunkNoticeFile = {
  pages: number;
  characters?: number | null;
  documentType: DocumentType;
  chunkSize?: ChunkSize;
  chunkCounts?: ChunkCounts | null;
};

export function resolvePcaChunkThreshold(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? Math.trunc(value)
    : DEFAULT_PCA_CHUNK_THRESHOLD;
}

export function parseChunkCounts(value: unknown): ChunkCounts | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const source = value as Record<string, unknown>;
  const counts = {} as ChunkCounts;
  for (const option of CHUNK_SIZE_OPTIONS) {
    const count = source[option];
    if (typeof count !== "number" || !Number.isFinite(count) || count < 0) {
      return null;
    }
    counts[option] = Math.trunc(count);
  }
  return counts;
}

/** Chunk estimate from a character count, matching the Python estimator. */
export function estimateChunksFromCharacters(characters: number, tokens: ChunkSize): number {
  if (!(characters > 0)) {
    return 0;
  }
  const overlap = chunkOverlap(tokens);
  const estimatedTokens = Math.max(1, Math.ceil(characters / CHARS_PER_TOKEN));
  if (estimatedTokens <= tokens) {
    return 1;
  }
  return 1 + Math.ceil((estimatedTokens - tokens) / Math.max(1, tokens - overlap));
}

function fileChunkSize(file: ChunkNoticeFile): ChunkSize {
  return file.chunkSize ?? DOCUMENT_TYPE_PRESETS[file.documentType].tokens;
}

export function fileChunkCount(file: ChunkNoticeFile): number {
  if (file.chunkCounts) {
    return file.chunkCounts[fileChunkSize(file)];
  }
  const characters =
    file.characters && file.characters > 0 ? file.characters : Math.max(0, file.pages) * CHARS_PER_PAGE;
  return estimateChunksFromCharacters(characters, fileChunkSize(file));
}

export type ChunkNotice = {
  kind: "empty" | "estimate" | "actual";
  count: number;
  exceeds: boolean;
  message: string;
};

function fmt(value: number): string {
  return value.toLocaleString("en-US");
}

function chunks(value: number): string {
  return `${fmt(value)} chunk${value === 1 ? "" : "s"}`;
}

export function pcaThresholdExplanation(threshold: number): string {
  return `Collections over ${fmt(threshold)} chunks use PCA-256 retrieval: the top ${PCA_CANDIDATE_LIMIT} PCA-256 matches are found first and then re-ranked with the full embeddings. Smaller collections search the full embeddings directly.`;
}

export function buildChunkNotice({
  pending,
  trainedCount,
  trained,
  legacy = false,
  threshold = DEFAULT_PCA_CHUNK_THRESHOLD,
}: {
  pending: readonly ChunkNoticeFile[];
  trainedCount: number | null;
  trained: boolean;
  legacy?: boolean;
  threshold?: number;
}): ChunkNotice {
  const limit = fmt(threshold);
  const actualRoute = (count: number) =>
    count > threshold
      ? `Above the ${limit}-chunk threshold, so questions use PCA-256 retrieval.`
      : `At or below the ${limit}-chunk threshold, so questions search the full embeddings directly.`;

  if (trained && trainedCount !== null && pending.length === 0) {
    return {
      kind: "actual",
      count: trainedCount,
      exceeds: trainedCount > threshold,
      message: legacy
        ? `Trained collection: ${chunks(trainedCount)}. This collection still uses the older autoencoder until it is retrained.`
        : `Trained collection: ${chunks(trainedCount)}. ${actualRoute(trainedCount)}`,
    };
  }
  if (pending.length === 0) {
    return { kind: "empty", count: 0, exceeds: false, message: "" };
  }
  const added = pending.reduce((sum, file) => sum + fileChunkCount(file), 0);
  const count = (trained && trainedCount !== null ? trainedCount : 0) + added;
  const exceeds = count > threshold;
  const outcome = exceeds
    ? `This exceeds the ${limit}-chunk threshold, so questions will use PCA-256 retrieval.`
    : `This does not exceed the ${limit}-chunk threshold, so questions will search the full embeddings directly.`;
  const sizes = [...new Set(pending.map(fileChunkSize))].sort(
    (a, b) => a - b,
  );
  const sizeLabel = `${sizes.join("/")} tokens per chunk`;
  const basis =
    trained && trainedCount !== null
      ? ` (${chunks(trainedCount)} trained plus ${fmt(added)} new at ${sizeLabel})`
      : ` at ${sizeLabel}`;
  return {
    kind: "estimate",
    count,
    exceeds,
    message: `Estimated ${chunks(count)}${basis}. ${outcome}`,
  };
}
