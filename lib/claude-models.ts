// Keep in sync with CLAUDE_MODEL in services/python/corpusfit/claude_chat.py.
// ID comes from https://platform.claude.com/docs/en/about-claude/models/overview
export const CLAUDE_MODEL = "claude-sonnet-5-6";
export const CLAUDE_MODEL_LABEL = "Claude Sonnet 5.6";

export type ClaudeModelId = typeof CLAUDE_MODEL;

export type ClaudeHealth = {
  configured: boolean;
  model: ClaudeModelId;
};

export class ClaudeModelError extends Error {
  constructor() {
    super(`Unsupported Claude model. Answer generation only uses ${CLAUDE_MODEL}.`);
    this.name = "ClaudeModelError";
  }
}

export function isClaudeModel(value: unknown): value is ClaudeModelId {
  return value === CLAUDE_MODEL;
}

export function claudeModelLabel(id: string): string {
  return isClaudeModel(id) ? CLAUDE_MODEL_LABEL : id;
}

/** Accept a missing or locked Claude model from a client and reject anything else. */
export function checkClaudeModel(value: unknown): void {
  if (value === undefined || value === null || value === "") {
    return;
  }
  const candidate = typeof value === "string" ? value.trim() : value;
  if (!isClaudeModel(candidate)) {
    throw new ClaudeModelError();
  }
}

export function toClaudeHealth(raw?: { configured?: boolean }): ClaudeHealth {
  return {
    configured: Boolean(raw?.configured),
    model: CLAUDE_MODEL,
  };
}
