import { NextResponse } from "next/server";
import { cookies } from "next/headers";
import { formatAskAnswer, type AskHit } from "@/lib/ask-answer";
import { canAskQuestion } from "@/lib/limits";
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
    corpusId?: number;
  };
  const question = (body.question || "").trim();
  const cookieStore = await cookies();
  const cookieCorpus = Number(cookieStore.get(CORPUS_COOKIE)?.value || "");
  const corpusId = Number(body.corpusId || cookieCorpus);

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
  if (!Number.isInteger(corpusId) || corpusId < 1) {
    return attachSession(
      NextResponse.json(
        { error: "Train a collection before asking a question." },
        { status: 400 },
      ),
    );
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
    const response = await pythonFetch("/retrieve", {
      method: "POST",
      body: JSON.stringify({
        question,
        corpus_id: corpusId,
        session_id: sessionId,
      }),
    });
    const payload = (await response.json().catch(() => ({}))) as {
      detail?: string;
      hits?: Hit[];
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
      manifold_threshold?: number;
      fallback_reason?: string | null;
      candidate_count?: number;
      keep_count?: number;
      rewritten_answer?: string | null;
      rewrite_used?: boolean;
      rewrite_model?: string | null;
      rewrite_fallback?: string | null;
    };
    if (!response.ok) {
      return attachSession(
        NextResponse.json(
          {
            error:
              payload.detail ||
              `Ask failed with HTTP ${response.status}. Train a collection and confirm MariaDB is reachable.`,
            quota,
          },
          { status: response.status },
        ),
      );
    }

    const nextQuota = await consumeQuestion(sessionId);
    const hits = payload.hits || [];
    const rewriteUsed = Boolean(payload.rewrite_used && payload.rewritten_answer);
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
        }),
        hits,
        quota: nextQuota,
        retrieval: {
          questionChunks: payload.question_chunk_count,
          corpusChunks: payload.corpus_chunk_count,
          retrievalPath: payload.retrieval_path || "256d->full",
          coarseCandidates: payload.coarse_candidate_count ?? null,
          coarseThreshold: payload.coarse_threshold ?? null,
          manifoldThreshold: payload.manifold_threshold ?? 0.45,
          fallbackReason: payload.fallback_reason || null,
          candidates: payload.candidate_count,
          kept: payload.keep_count,
          stubEmbeddings: Boolean(payload.stub_embeddings),
          embeddingDim,
          embeddingProvider: payload.embedding_provider || null,
          embeddingModel: payload.embedding_model || null,
          rewriteUsed,
          rewriteModel: payload.rewrite_model || null,
          rewriteFallback: payload.rewrite_fallback || null,
          elapsedMs: payload.elapsed_ms ?? Date.now() - embedStarted,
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
