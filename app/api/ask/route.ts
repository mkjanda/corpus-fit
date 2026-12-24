import { NextResponse } from "next/server";
import { cookies } from "next/headers";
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

type Hit = {
  chunk_id: number;
  document_id: number;
  similarity_256: number;
  similarity_1500: number;
  body: string;
};

function formatAnswer(question: string, hits: Hit[], stub: boolean): string {
  if (hits.length === 0) {
    return "No passages in this collection were close enough to that question on the 256-d manifold (cosine must be greater than 0.75).";
  }
  const intro = stub
    ? "Retrieved passages (stub embeddings; local Qwen was not reachable):"
    : "Retrieved passages:";
  const blocks = hits.map((hit, index) => {
    const preview = hit.body.trim();
    return `${index + 1}. [1500-d ${hit.similarity_1500.toFixed(3)} · 256-d ${hit.similarity_256.toFixed(3)}]\n${preview}`;
  });
  return `${intro}\n\nQuestion: ${question}\n\n${blocks.join("\n\n")}\n\nA language-model rewrite is not configured in this repository, so the answer is the re-ranked passage set.`;
}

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
      elapsed_ms?: number;
      question_chunk_count?: number;
      corpus_chunk_count?: number;
      candidate_count?: number;
      keep_count?: number;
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
    return attachSession(
      NextResponse.json({
        answer: formatAnswer(question, hits, Boolean(payload.stub_embeddings)),
        hits,
        quota: nextQuota,
        retrieval: {
          questionChunks: payload.question_chunk_count,
          corpusChunks: payload.corpus_chunk_count,
          candidates: payload.candidate_count,
          kept: payload.keep_count,
          stubEmbeddings: Boolean(payload.stub_embeddings),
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
