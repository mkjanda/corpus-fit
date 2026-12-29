import { NextResponse } from "next/server";
import { toClaudeHealth, type ClaudeHealth } from "@/lib/claude-models";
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
  pca_chunk_threshold?: number;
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
  claude?: { configured?: boolean; model?: string | null; error?: string | null };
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
    claude: ClaudeHealth;
    chatProvider: "claude" | "qwen";
    chatModel: string | null;
    database: { reachable: boolean; detail: string };
    pcaChunkThreshold?: number;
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
    claude: toClaudeHealth(),
    chatProvider: "qwen",
    chatModel: null,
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
      const claude = toClaudeHealth(payload.claude);
      const qwenChatModel = payload.qwen_chat_model || null;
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
        ...(typeof payload.pca_chunk_threshold === "number"
          ? { pcaChunkThreshold: payload.pca_chunk_threshold }
          : {}),
        qwenChatModel,
        claude,
        chatProvider: claude.configured ? "claude" : "qwen",
        chatModel: claude.configured ? claude.model : qwenChatModel,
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
