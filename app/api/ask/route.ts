import { NextResponse } from "next/server";
import { EMBEDDING_DIM, MANIFOLD_DIM } from "@/lib/dimensions";
import { pythonFetch } from "@/lib/python-service";
import { readSessionId } from "@/lib/session";

type LogEntry = {
  stage: "ingest" | "embed" | "train" | "project" | "retrieve" | "debug";
  level: "minimal" | "normal" | "debug";
  message: string;
};

export async function POST(request: Request) {
  const sessionId = await readSessionId();
  const body = (await request.json().catch(() => ({}))) as {
    question?: string;
    collection?: string;
  };
  const question = (body.question || "").trim();
  const collection = body.collection || "britannica";
  const log: LogEntry[] = [];

  if (!question) {
    return NextResponse.json(
      { error: "A question is required.", log },
      { status: 400 },
    );
  }

  log.push({
    stage: "debug",
    level: "debug",
    message: sessionId
      ? "Session cookie present."
      : "No session cookie on this request.",
  });
  log.push({
    stage: "retrieve",
    level: "normal",
    message: `Two-stage retrieval planned: ${MANIFOLD_DIM}-d neighbors, then ${EMBEDDING_DIM}-d re-rank.`,
  });

  try {
    const embedResponse = await pythonFetch("/embed", {
      method: "POST",
      body: JSON.stringify({ texts: [question] }),
    });
    if (embedResponse.ok) {
      const embedPayload = (await embedResponse.json()) as {
        dim?: number;
        stub?: boolean;
      };
      log.push({
        stage: "embed",
        level: "normal",
        message: `Question embedded to ${embedPayload.dim ?? EMBEDDING_DIM} dimensions${
          embedPayload.stub ? " (skeleton stub; third-party model not configured)" : ""
        }.`,
      });
    } else {
      log.push({
        stage: "embed",
        level: "normal",
        message: `Python embed endpoint returned HTTP ${embedResponse.status}.`,
      });
    }
  } catch {
    log.push({
      stage: "embed",
      level: "normal",
      message:
        "Python service is not reachable. Start it to embed, train, and project.",
    });
  }

  log.push({
    stage: "retrieve",
    level: "minimal",
    message:
      collection === "britannica"
        ? "Britannica index is not loaded in this skeleton."
        : "User-collection retrieval is not implemented yet.",
  });

  return NextResponse.json({
    answer:
      "This skeleton can embed a question when the Python service is running. Passage retrieval, re-ranking, and language-model answers are not wired yet, and no Britannica passages are included in the repository.",
    collection,
    log,
  });
}
