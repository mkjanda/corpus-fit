export type AskHit = {
  chunk_id: number;
  document_id?: number;
  similarity_32?: number | null;
  similarity_256: number;
  similarity_1500: number;
  body: string;
};

export type AskAnswerInput = {
  question: string;
  hits: AskHit[];
  stub: boolean;
  embeddingDim?: number;
  manifoldThreshold?: number | null;
  coarseThreshold?: number | null;
  retrievalPath?: string;
  rewrittenAnswer?: string | null;
  rewriteFallback?: string | null;
  rewriteProvider?: "claude" | "qwen";
};

export const PCA_RETRIEVAL_PATH = "pca256->full";
export const EXACT_RETRIEVAL_PATH = "full";

export function isPcaRetrievalPath(retrievalPath: string | null | undefined): boolean {
  return retrievalPath === PCA_RETRIEVAL_PATH || retrievalPath === EXACT_RETRIEVAL_PATH;
}

/** Describe the retrieval stages of one question for the Developer Log. */
export function formatRetrievalStages(retrieval: {
  retrievalPath?: string | null;
  coarseCandidates?: number | null;
  coarseThreshold?: number | null;
  manifoldThreshold?: number | null;
  candidates?: number | null;
  corpusChunks?: number | null;
}): string {
  const candidates = retrieval.candidates ?? "?";
  const corpus = retrieval.corpusChunks ?? "?";
  if (retrieval.retrievalPath === PCA_RETRIEVAL_PATH) {
    return `PCA-256 top ${candidates} of ${corpus} corpus chunks -> full-vector re-rank`;
  }
  if (retrieval.retrievalPath === EXACT_RETRIEVAL_PATH) {
    return `exact full-vector search of ${candidates} corpus chunks`;
  }
  const manifoldMin =
    typeof retrieval.manifoldThreshold === "number" ? retrieval.manifoldThreshold.toFixed(2) : "0.45";
  return typeof retrieval.coarseCandidates === "number"
    ? `32-d (>= ${(retrieval.coarseThreshold ?? 0.9).toFixed(2)}): ${retrieval.coarseCandidates} -> 256-d (>= ${manifoldMin}): ${candidates} of ${corpus} corpus chunks`
    : `256-d (>= ${manifoldMin}): ${candidates} of ${corpus} corpus chunks`;
}

export function formatPassageAnswer(
  question: string,
  hits: AskHit[],
  stub: boolean,
  embeddingDim = 1500,
  options?: {
    manifoldThreshold?: number | null;
    coarseThreshold?: number | null;
    retrievalPath?: string;
  },
): string {
  if (hits.length === 0) {
    if (isPcaRetrievalPath(options?.retrievalPath)) {
      return "No passages in this collection were found for that question.";
    }
    if (options?.retrievalPath === "32d->256d->full") {
      const coarse = (options.coarseThreshold ?? 0.9).toFixed(2);
      const manifold = (options.manifoldThreshold ?? 0.75).toFixed(2);
      return `No passages in this collection passed the tiered retrieval cascade (32-d cosine >= ${coarse}, 256-d cosine >= ${manifold}).`;
    }
    return "No passages in this collection were close enough to that question on the 256-d manifold (cosine must be greater than 0.45).";
  }
  const dim = Number.isFinite(embeddingDim) && embeddingDim > 0 ? Math.trunc(embeddingDim) : 1500;
  const intro = stub
    ? "Retrieved passages (stub embeddings; no embedding provider was reachable):"
    : "Retrieved passages:";
  const blocks = hits.map((hit, index) => {
    const preview = hit.body.trim();
    const coarseScore =
      typeof hit.similarity_32 === "number"
        ? ` · 32-d ${hit.similarity_32.toFixed(3)}`
        : "";
    return `${index + 1}. [${dim}-d ${hit.similarity_1500.toFixed(3)} · 256-d ${hit.similarity_256.toFixed(3)}${coarseScore}]\n${preview}`;
  });
  return `${intro}\n\nQuestion: ${question}\n\n${blocks.join("\n\n")}`;
}

export function formatAskAnswer(input: AskAnswerInput): string {
  const rewritten = (input.rewrittenAnswer || "").trim();
  const dim = input.embeddingDim ?? 1500;
  const thresholdOptions = {
    manifoldThreshold: input.manifoldThreshold,
    coarseThreshold: input.coarseThreshold,
    retrievalPath: input.retrievalPath,
  };
  if (input.hits.length === 0) {
    return formatPassageAnswer(input.question, input.hits, input.stub, dim, thresholdOptions);
  }
  if (rewritten) {
    if (input.stub) {
      return `${rewritten}\n\nRetrieval used stub embeddings because no embedding provider was reachable.`;
    }
    return rewritten;
  }
  const passages = formatPassageAnswer(
    input.question,
    input.hits,
    input.stub,
    dim,
    thresholdOptions,
  );
  const reason = (input.rewriteFallback || "").trim();
  const writer = input.rewriteProvider === "claude" ? "Claude answer" : "Local Qwen rewrite";
  const fallback = reason
    ? `${writer} was unavailable (${reason}), so the answer is the re-ranked passage set.`
    : `${writer} was unavailable, so the answer is the re-ranked passage set.`;
  return `${passages}\n\n${fallback}`;
}

/** Retrieval diagnostics from the Python service's `stats` payload. */
export type RetrievalStats = {
  summary?: string;
  search_mode?: string;
  candidate_limit_256?: number;
  candidate_cutoff_256?: number | null;
  scored_full?: number;
  legacy_autoencoder?: boolean;
  warnings?: string[];
  timings_ms?: Record<string, number>;
  empty_reason?: string | null;
  pass_fraction_32?: number | null;
  pass_fraction_256?: number | null;
  question_nonzero_256_units?: number;
  scored_candidates?: number;
  score_256_min?: number | null;
  score_256_median?: number | null;
  score_256_max?: number | null;
  kept_margin_256?: (number | null)[];
  kept_margin_256_min?: number | null;
  kept_rank_256?: number[];
  worst_kept_rank_256?: number | null;
  rank_correlation?: number | null;
  full_score_median?: number | null;
  full_score_p99?: number | null;
  keep_cutoff?: number | null;
};

/** Developer Log entries for one question's retrieval statistics. */
export function retrievalStatsLogs(
  stats: RetrievalStats | null | undefined,
): { level: "info" | "warn"; message: string }[] {
  if (!stats || typeof stats !== "object") {
    return [];
  }
  const entries: { level: "info" | "warn"; message: string }[] = [];
  if (typeof stats.summary === "string" && stats.summary.trim()) {
    entries.push({ level: "info", message: `Retrieval stats: ${stats.summary.trim()}` });
  }
  if (Array.isArray(stats.warnings)) {
    for (const warning of stats.warnings) {
      if (typeof warning === "string" && warning.trim()) {
        entries.push({ level: "warn", message: `Retrieval stats warning: ${warning.trim()}.` });
      }
    }
  }
  return entries;
}
