import { NextResponse } from "next/server";
import { cookies } from "next/headers";
import { formatAskAnswer, isPcaRetrievalPath, type AskHit, type RetrievalStats } from "@/lib/ask-answer";
import { ClaudeModelError, checkClaudeModel } from "@/lib/claude-models";
import {
  AskTargetError,
  resolveAskTarget,
} from "@/lib/corpus-sources";
import { canAskQuestion } from "@/lib/limits";
import { touchCorpusAccess } from "@/lib/db";
import { identityHeaders } from "@/lib/page-usage";
import { pythonFetch } from "@/lib/python-service";
import { consumeQuestion, readQuota } from "@/lib/quota-store";
import { CORPUS_COOKIE } from "@/lib/session-cookies";
import {
  SESSION_COOKIE,
  newSessionToken,
  readSessionId,
  sessionCookieOptions,
} from "@/lib/session";

type Hit = AskHit;

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const existing = await readSessionId();
  const sessionId = existing || newSessionToken();
  const body = (await request.json().catch(() => ({}))) as {
    question?: string;
    corpusId?: unknown;
    corpus_id?: unknown;
    corpusSource?: unknown;
    corpus_source?: unknown;
    claudeModel?: unknown;
    claude_model?: unknown;
  };
  const question = (body.question || "").trim();
  const cookieStore = await cookies();
  const rawCookieCorpus = cookieStore.get(CORPUS_COOKIE)?.value;
  const cookieCorpus = rawCookieCorpus ? Number(rawCookieCorpus) : null;

  const attachSession = (response: NextResponse) => {
    if (!existing) {
      response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
    }
    return response;
  };

  if (!question) {
    return attachSession(
      NextResponse.json({ error: "A question is required." }, { status: 400 }),
    );
  }

  let target;
  try {
    target = resolveAskTarget({
      corpusSource: body.corpusSource ?? body.corpus_source,
      corpusId: body.corpusId ?? body.corpus_id,
      cookieCorpusId: cookieCorpus,
    });
  } catch (error) {
    if (error instanceof AskTargetError) {
      return attachSession(
        NextResponse.json({ error: error.message }, { status: error.status }),
      );
    }
    return attachSession(
      NextResponse.json({ error: "Invalid question target." }, { status: 400 }),
    );
  }

  try {
    checkClaudeModel(body.claudeModel);
    checkClaudeModel(body.claude_model);
  } catch (error) {
    if (error instanceof ClaudeModelError) {
      return attachSession(NextResponse.json({ error: error.message }, { status: 400 }));
    }
    throw error;
  }

  const quota = await readQuota(sessionId);
  if (!canAskQuestion(quota.used)) {
    return attachSession(
      NextResponse.json(
        {
          error: `Daily limit reached: ${quota.limit} questions per day.`,
          quota,
        },
        { status: 429 },
      ),
    );
  }

  try {
    const embedStarted = Date.now();
    const response = await pythonFetch("/ask", {
      method: "POST",
      headers: identityHeaders(request, sessionId),
      body: JSON.stringify({
        question,
        corpus_id: target.corpusId,
        corpus_source: target.corpusSource,
        session_id: sessionId,
      }),
    });
    const payload = (await response.json().catch(() => ({}))) as {
      detail?: string;
      hits?: Hit[];
      corpus_id?: number;
      corpus_source?: string;
      corpus_label?: string;
      stub_embeddings?: boolean;
      embedding_dim?: number;
      embedding_provider?: string;
      embedding_model?: string;
      elapsed_ms?: number;
      question_chunk_count?: number;
      corpus_chunk_count?: number;
      retrieval_path?: string;
      coarse_candidate_count?: number | null;
      coarse_threshold?: number | null;
      manifold_threshold?: number | null;
      fallback_reason?: string | null;
      candidate_count?: number;
      keep_count?: number;
      rewritten_answer?: string | null;
      rewrite_used?: boolean;
      rewrite_model?: string | null;
      rewrite_provider?: string;
      rewrite_fallback?: string | null;
      stats?: RetrievalStats | null;
    };
    if (!response.ok) {
      return attachSession(
        NextResponse.json(
          {
            error:
              payload.detail ||
              (target.corpusSource === "britannica"
                ? `Could not query ${target.corpusLabel} (HTTP ${response.status}). Confirm corpus #${target.corpusId} is loaded and MariaDB is reachable.`
                : `Ask failed with HTTP ${response.status}. Train a collection and confirm MariaDB is reachable.`),
            quota,
          },
          { status: response.status },
        ),
      );
    }

    if (target.corpusSource === "user") {
      await touchCorpusAccess(target.corpusId, sessionId).catch(() => false);
    }
    const nextQuota = await consumeQuestion(sessionId);
    const hits = payload.hits || [];
    const rewriteUsed = Boolean(payload.rewrite_used && payload.rewritten_answer);
    const rewriteProvider = payload.rewrite_provider === "claude" ? "claude" : "qwen";
    const embeddingDim =
      typeof payload.embedding_dim === "number" && payload.embedding_dim > 0
        ? payload.embedding_dim
        : 1500;
    return attachSession(
      NextResponse.json({
        answer: formatAskAnswer({
          question,
          hits,
          stub: Boolean(payload.stub_embeddings),
          embeddingDim,
          manifoldThreshold: payload.manifold_threshold,
          coarseThreshold: payload.coarse_threshold,
          retrievalPath: payload.retrieval_path,
          rewrittenAnswer: rewriteUsed ? payload.rewritten_answer : null,
          rewriteFallback: payload.rewrite_fallback,
          rewriteProvider,
        }),
        hits,
        quota: nextQuota,
        corpusId: payload.corpus_id ?? target.corpusId,
        corpusSource: payload.corpus_source || target.corpusSource,
        corpusLabel: payload.corpus_label || target.corpusLabel,
        retrieval: {
          corpusId: payload.corpus_id ?? target.corpusId,
          corpusSource: payload.corpus_source || target.corpusSource,
          corpusLabel: payload.corpus_label || target.corpusLabel,
          questionChunks: payload.question_chunk_count,
          corpusChunks: payload.corpus_chunk_count,
          retrievalPath: payload.retrieval_path || "256d->full",
          coarseCandidates: payload.coarse_candidate_count ?? null,
          coarseThreshold: payload.coarse_threshold ?? null,
          manifoldThreshold: isPcaRetrievalPath(payload.retrieval_path)
            ? null
            : (payload.manifold_threshold ?? 0.45),
          fallbackReason: payload.fallback_reason || null,
          candidates: payload.candidate_count,
          kept: payload.keep_count,
          stubEmbeddings: Boolean(payload.stub_embeddings),
          embeddingDim,
          embeddingProvider: payload.embedding_provider || null,
          embeddingModel: payload.embedding_model || null,
          rewriteUsed,
          rewriteProvider,
          rewriteModel: payload.rewrite_model || null,
          rewriteFallback: payload.rewrite_fallback || null,
          elapsedMs: payload.elapsed_ms ?? Date.now() - embedStarted,
          stats: payload.stats && typeof payload.stats === "object" ? payload.stats : null,
        },
      }),
    );
  } catch (error) {
    return attachSession(
      NextResponse.json(
        {
          error:
            error instanceof Error
              ? `Python service is not reachable: ${error.message}`
              : "Python service is not reachable. Start it to ask questions.",
          quota,
        },
        { status: 503 },
      ),
    );
  }
}
