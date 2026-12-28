export type AskHit = {
  chunk_id: number;
  document_id?: number;
  similarity_256: number;
  similarity_1500: number;
  body: string;
};

export type AskAnswerInput = {
  question: string;
  hits: AskHit[];
  stub: boolean;
  embeddingDim?: number;
  rewrittenAnswer?: string | null;
  rewriteFallback?: string | null;
};

export function formatPassageAnswer(
  question: string,
  hits: AskHit[],
  stub: boolean,
  embeddingDim = 1500,
): string {
  if (hits.length === 0) {
    return "No passages in this collection were close enough to that question on the 256-d manifold (cosine must be greater than 0.45).";
  }
  const dim = Number.isFinite(embeddingDim) && embeddingDim > 0 ? Math.trunc(embeddingDim) : 1500;
  const intro = stub
    ? "Retrieved passages (stub embeddings; no embedding provider was reachable):"
    : "Retrieved passages:";
  const blocks = hits.map((hit, index) => {
    const preview = hit.body.trim();
    return `${index + 1}. [${dim}-d ${hit.similarity_1500.toFixed(3)} · 256-d ${hit.similarity_256.toFixed(3)}]\n${preview}`;
  });
  return `${intro}\n\nQuestion: ${question}\n\n${blocks.join("\n\n")}`;
}

export function formatAskAnswer(input: AskAnswerInput): string {
  const rewritten = (input.rewrittenAnswer || "").trim();
  const dim = input.embeddingDim ?? 1500;
  if (input.hits.length === 0) {
    return formatPassageAnswer(input.question, input.hits, input.stub, dim);
  }
  if (rewritten) {
    if (input.stub) {
      return `${rewritten}\n\nRetrieval used stub embeddings because no embedding provider was reachable.`;
    }
    return rewritten;
  }
  const passages = formatPassageAnswer(input.question, input.hits, input.stub, dim);
  const reason = (input.rewriteFallback || "").trim();
  const fallback = reason
    ? `Local Qwen rewrite was unavailable (${reason}), so the answer is the re-ranked passage set.`
    : "Local Qwen rewrite was unavailable, so the answer is the re-ranked passage set.";
  return `${passages}\n\n${fallback}`;
}
