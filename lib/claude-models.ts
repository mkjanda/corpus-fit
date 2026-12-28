// Keep in sync with CLAUDE_MODELS in services/python/corpusfit/claude_chat.py.
// IDs come from https://platform.claude.com/docs/en/about-claude/models/overview
export const CLAUDE_MODELS = [
  { id: "claude-sonnet-5-6", label: "Claude Sonnet 5.6" },
  { id: "claude-opus-5-6", label: "Claude Opus 5.6" },
  { id: "claude-haiku-5-5", label: "Claude Haiku 5.5" },
  { id: "claude-fable-5-2", label: "Claude Fable 5.2" },
] as const;

export type ClaudeModelId = (typeof CLAUDE_MODELS)[number]["id"];

export const DEFAULT_CLAUDE_MODEL: ClaudeModelId = "claude-sonnet-5-6";

export type ClaudeHealth = {
  configured: boolean;
  model: ClaudeModelId | null;
  defaultModel: ClaudeModelId;
  models: { id: ClaudeModelId; label: string }[];
  error: string | null;
};

export class ClaudeModelError extends Error {
  constructor() {
    super(
      `Unsupported Claude model. Choose one of: ${CLAUDE_MODELS.map((m) => m.id).join(", ")}.`,
    );
    this.name = "ClaudeModelError";
  }
}

export function isClaudeModel(value: unknown): value is ClaudeModelId {
  return typeof value === "string" && CLAUDE_MODELS.some((model) => model.id === value);
}

export function claudeModelLabel(id: string): string {
  return CLAUDE_MODELS.find((model) => model.id === id)?.label ?? id;
}

/** Parse an optional per-request Claude model. Missing means the server default. */
export function parseClaudeModel(value: unknown): ClaudeModelId | null {
  if (value === undefined || value === null || value === "") {
    return null;
  }
  const candidate = typeof value === "string" ? value.trim() : value;
  if (!isClaudeModel(candidate)) {
    throw new ClaudeModelError();
  }
  return candidate;
}

export function toClaudeHealth(raw?: {
  configured?: boolean;
  model?: string | null;
  error?: string | null;
}): ClaudeHealth {
  const error = typeof raw?.error === "string" && raw.error ? raw.error : null;
  const model = isClaudeModel(raw?.model) ? raw.model : error ? null : DEFAULT_CLAUDE_MODEL;
  return {
    configured: Boolean(raw?.configured),
    model,
    defaultModel: DEFAULT_CLAUDE_MODEL,
    models: CLAUDE_MODELS.map((item) => ({ ...item })),
    error,
  };
}
