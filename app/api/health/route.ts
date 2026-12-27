import { NextResponse } from "next/server";
import { pingDatabase } from "@/lib/db";
import { pythonFetch } from "@/lib/python-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export type EmbeddingProvider = "voyage" | "qwen" | "stub";

export type VoyageHealth = {
  configured: boolean;
  model: string;
  outputDimension: number | null;
  projectName: string | null;
  projectId: string | null;
};

type PythonHealthResponse = {
  embedding_dim?: number;
  embedding_provider?: EmbeddingProvider;
  embedding_model?: string;
  voyage?: {
    configured?: boolean;
    model?: string;
    output_dimension?: number | null;
    project_name?: string | null;
    project_id?: string | null;
  };
  qwen_reachable?: boolean;
  qwen_chat_model?: string;
  database?: { reachable?: boolean; detail?: string };
};

export async function GET() {
  let python: {
    reachable: boolean;
    detail: string;
    embeddingDim: number;
    embeddingProvider: EmbeddingProvider;
    embeddingModel: string;
    voyage: VoyageHealth;
    qwenReachable: boolean;
    qwenChatModel: string | null;
    database: { reachable: boolean; detail: string };
  } = {
    reachable: false,
    detail: "unreachable",
    embeddingDim: 1500,
    embeddingProvider: "stub",
    embeddingModel: "stub",
    voyage: {
      configured: false,
      model: "voyage-4-large",
      outputDimension: 1024,
      projectName: null,
      projectId: null,
    },
    qwenReachable: false,
    qwenChatModel: null,
    database: { reachable: false, detail: "python service unreachable" },
  };
  try {
    const response = await pythonFetch("/health", { timeoutMs: 15_000 });
    if (response.ok) {
      const payload = (await response.json()) as PythonHealthResponse;
      const qwenReachable = Boolean(payload.qwen_reachable);
      const voyageConfigured = Boolean(payload.voyage?.configured);
      const embeddingProvider: EmbeddingProvider =
        payload.embedding_provider === "voyage" ||
        payload.embedding_provider === "qwen" ||
        payload.embedding_provider === "stub"
          ? payload.embedding_provider
          : voyageConfigured
            ? "voyage"
            : qwenReachable
              ? "qwen"
              : "stub";
      const embeddingDim =
        typeof payload.embedding_dim === "number" && payload.embedding_dim > 0
          ? payload.embedding_dim
          : embeddingProvider === "voyage"
            ? 1024
            : 1500;
      const embeddingModel =
        payload.embedding_model ||
        (embeddingProvider === "voyage"
          ? payload.voyage?.model || "voyage-4-large"
          : embeddingProvider === "qwen"
            ? "qwen3-embedding:latest"
            : "stub");
      python = {
        reachable: true,
        detail: "ok",
        embeddingDim,
        embeddingProvider,
        embeddingModel,
        voyage: {
          configured: voyageConfigured,
          model: payload.voyage?.model || "voyage-4-large",
          outputDimension:
            typeof payload.voyage?.output_dimension === "number"
              ? payload.voyage.output_dimension
              : null,
          projectName: payload.voyage?.project_name || null,
          projectId: payload.voyage?.project_id || null,
        },
        qwenReachable,
        qwenChatModel: payload.qwen_chat_model || null,
        database: {
          reachable: Boolean(payload.database?.reachable),
          detail: payload.database?.detail || "unknown",
        },
      };
    } else {
      python = {
        ...python,
        reachable: false,
        detail: `HTTP ${response.status}`,
      };
    }
  } catch (error) {
    python = {
      ...python,
      reachable: false,
      detail: error instanceof Error ? error.message : "unreachable",
    };
  }

  const database = await pingDatabase();

  return NextResponse.json({
    ok: true,
    python,
    databaseConfigured: database.detail !== "DATABASE_URL is not set",
    database,
  });
}
