/** Preset and user corpus source validation for CorpusFit QA and mutations. */

export const BRITANNICA_CORPUS_ID = 1;
export const BRITANNICA_CORPUS_LABEL = "The Encyclopedia Britannica (1911)";
export const PROTECTED_CORPUS_IDS: ReadonlySet<number> = new Set([
  BRITANNICA_CORPUS_ID,
]);

export const CORPUS_SOURCES = ["user", "britannica"] as const;
export type CorpusSource = (typeof CORPUS_SOURCES)[number];

export class AskTargetError extends Error {
  readonly status: 400 | 403;

  constructor(status: 400 | 403, message: string) {
    super(message);
    this.name = "AskTargetError";
    this.status = status;
  }
}

export type ResolvedAskTarget = {
  corpusSource: CorpusSource;
  corpusId: number;
  corpusLabel: string;
};

export function isProtectedCorpusId(corpusId: unknown): boolean {
  return (
    typeof corpusId === "number" &&
    Number.isInteger(corpusId) &&
    PROTECTED_CORPUS_IDS.has(corpusId)
  );
}

function parseOptionalCorpusId(raw: unknown): {
  provided: boolean;
  value: number | null;
} {
  if (raw === undefined || raw === null || raw === "") {
    return { provided: false, value: null };
  }
  const parsed = typeof raw === "number" ? raw : Number(raw);
  return { provided: true, value: parsed };
}

export function resolveAskTarget(input: {
  corpusSource?: unknown;
  corpusId?: unknown;
  cookieCorpusId?: number | null;
}): ResolvedAskTarget {
  const rawSource =
    input.corpusSource === undefined ||
    input.corpusSource === null ||
    input.corpusSource === ""
      ? "user"
      : typeof input.corpusSource === "string"
        ? input.corpusSource.trim().toLowerCase()
        : null;

  if (rawSource !== "user" && rawSource !== "britannica") {
    throw new AskTargetError(
      400,
      'Invalid corpusSource. Expected "user" or "britannica".',
    );
  }

  const parsedExplicit = parseOptionalCorpusId(input.corpusId);

  if (rawSource === "britannica") {
    if (
      parsedExplicit.provided &&
      (!Number.isInteger(parsedExplicit.value) ||
        parsedExplicit.value !== BRITANNICA_CORPUS_ID)
    ) {
      throw new AskTargetError(
        403,
        `The Encyclopedia Britannica (1911) source only allows querying corpus #${BRITANNICA_CORPUS_ID}.`,
      );
    }
    return {
      corpusSource: "britannica",
      corpusId: BRITANNICA_CORPUS_ID,
      corpusLabel: BRITANNICA_CORPUS_LABEL,
    };
  }

  const validCookieId =
    typeof input.cookieCorpusId === "number" &&
    Number.isInteger(input.cookieCorpusId) &&
    input.cookieCorpusId >= 1 &&
    !isProtectedCorpusId(input.cookieCorpusId)
      ? input.cookieCorpusId
      : null;

  if (parsedExplicit.provided) {
    const explicitId = parsedExplicit.value;
    if (explicitId === null || !Number.isInteger(explicitId) || explicitId < 1) {
      throw new AskTargetError(400, "corpusId must be a positive integer.");
    }
    if (isProtectedCorpusId(explicitId)) {
      throw new AskTargetError(
        403,
        `Corpus #${BRITANNICA_CORPUS_ID} is reserved for ${BRITANNICA_CORPUS_LABEL}. Select Britannica to query it.`,
      );
    }
    if (validCookieId === null || explicitId !== validCookieId) {
      throw new AskTargetError(
        403,
        "Unauthorized corpus_id: you may only query your own session collection or The Encyclopedia Britannica (1911).",
      );
    }
    return {
      corpusSource: "user",
      corpusId: explicitId,
      corpusLabel: `Collection ${explicitId}`,
    };
  }

  if (validCookieId === null) {
    throw new AskTargetError(
      400,
      "Train a collection before asking a question, or switch to The Encyclopedia Britannica (1911).",
    );
  }

  return {
    corpusSource: "user",
    corpusId: validCookieId,
    corpusLabel: `Collection ${validCookieId}`,
  };
}
