import mysql from "mysql2/promise";
import { BRITANNICA_CORPUS_ID, isProtectedCorpusId } from "@/lib/corpus-sources";
import { deleteEncoderArtifacts } from "@/lib/encoder-artifacts";

export const SESSION_CORPUS_TTL_DAYS = 14;
export const SESSION_CORPUS_TTL_SECONDS = SESSION_CORPUS_TTL_DAYS * 24 * 60 * 60;

export type CorpusRow = {
  id: number;
  session_id: string | null;
  last_access: Date | null;
};

export type CorpusDocumentRow = {
  id: number;
  filename: string;
  page_count: number;
};

function databaseUrl(): string | undefined {
  return process.env.DATABASE_URL;
}

export function isDatabaseConfigured(): boolean {
  return Boolean(databaseUrl());
}

export async function withConnection<T>(
  fn: (conn: mysql.Connection) => Promise<T>,
): Promise<T> {
  const url = databaseUrl();
  if (!url) {
    throw new Error("DATABASE_URL is not set");
  }
  const conn = await mysql.createConnection(url);
  try {
    return await fn(conn);
  } finally {
    await conn.end();
  }
}

export async function pingDatabase(): Promise<{ reachable: boolean; detail: string }> {
  if (!isDatabaseConfigured()) {
    return { reachable: false, detail: "DATABASE_URL is not set" };
  }
  try {
    await withConnection(async (conn) => {
      await conn.query("SELECT 1");
    });
    return { reachable: true, detail: "ok" };
  } catch (error) {
    return {
      reachable: false,
      detail: error instanceof Error ? error.message : "database unreachable",
    };
  }
}

function asCorpusId(value: unknown): number | null {
  const parsed = typeof value === "number" ? value : Number(value);
  if (!Number.isInteger(parsed) || parsed < 1) {
    return null;
  }
  return parsed;
}

/**
 * Delete non-Britannica corpora whose last_access is more than two weeks old.
 * Expiry is based on last_access, not creation time. Rows with a NULL
 * last_access are kept. Corpus #1 is never selected or deleted. Documents and
 * chunks cascade from the corpus row; encoder files for pruned user corpora
 * are removed from disk.
 */
export async function pruneExpiredSessionCorpora(
  maxAgeSeconds: number = SESSION_CORPUS_TTL_SECONDS,
): Promise<number[]> {
  if (!isDatabaseConfigured()) {
    return [];
  }
  if (!Number.isFinite(maxAgeSeconds) || maxAgeSeconds <= 0) {
    throw new Error("maxAgeSeconds must be positive");
  }
  return withConnection(async (conn) => {
    const [rows] = await conn.query(
      "SELECT id FROM corpus WHERE id != ? AND last_access IS NOT NULL AND last_access < DATE_SUB(NOW(), INTERVAL ? SECOND)",
      [BRITANNICA_CORPUS_ID, Math.trunc(maxAgeSeconds)],
    );
    const ids = (rows as Array<{ id: number }>)
      .map((row) => asCorpusId(row.id))
      .filter((id): id is number => id !== null && !isProtectedCorpusId(id));
    if (ids.length === 0) {
      return [];
    }
    await conn.query(
      `DELETE FROM corpus WHERE id IN (${ids.map(() => "?").join(",")}) AND id != ?`,
      [...ids, BRITANNICA_CORPUS_ID],
    );
    for (const corpusId of ids) {
      deleteEncoderArtifacts(corpusId);
    }
    return ids;
  });
}

/** Lists corpora for a session. Returns [] when the database is not configured. */
export async function listCorporaForSession(
  sessionId: string,
): Promise<CorpusRow[]> {
  if (!isDatabaseConfigured() || !sessionId) {
    return [];
  }
  return withConnection(async (conn) => {
    const [rows] = await conn.query(
      "SELECT id, session_id, last_access FROM corpus WHERE session_id = ? AND id != ? ORDER BY last_access DESC, id DESC",
      [sessionId, BRITANNICA_CORPUS_ID],
    );
    return rows as CorpusRow[];
  });
}

export async function loadDocumentsForCorpus(
  corpusId: number,
): Promise<CorpusDocumentRow[]> {
  if (!isDatabaseConfigured() || isProtectedCorpusId(corpusId)) {
    return [];
  }
  return withConnection(async (conn) => {
    const [rows] = await conn.query(
      "SELECT id, filename, page_count FROM documents WHERE corpus_id = ? ORDER BY id ASC",
      [corpusId],
    );
    return (rows as CorpusDocumentRow[]).map((row) => ({
      id: Number(row.id),
      filename: String(row.filename),
      page_count: Number(row.page_count) || 0,
    }));
  });
}

export async function countProjectedChunks(corpusId: number): Promise<number> {
  if (!isDatabaseConfigured() || isProtectedCorpusId(corpusId)) {
    return 0;
  }
  return withConnection(async (conn) => {
    const [rows] = await conn.query(
      "SELECT COUNT(*) AS projected FROM chunks INNER JOIN documents ON documents.id = chunks.document_id WHERE documents.corpus_id = ? AND chunks.vector_256 IS NOT NULL",
      [corpusId],
    );
    return Number((rows as Array<{ projected: number }>)[0]?.projected || 0);
  });
}

export async function corpusHasProjectedChunks(corpusId: number): Promise<boolean> {
  return (await countProjectedChunks(corpusId)) > 0;
}

/** Refresh last_access for a session-owned user corpus. Never updates corpus #1. */
export async function touchCorpusAccess(
  corpusId: number,
  sessionId: string,
): Promise<boolean> {
  if (
    !isDatabaseConfigured() ||
    !sessionId ||
    isProtectedCorpusId(corpusId)
  ) {
    return false;
  }
  return withConnection(async (conn) => {
    const [result] = await conn.query(
      "UPDATE corpus SET last_access = NOW() WHERE id = ? AND session_id = ? AND id != ?",
      [corpusId, sessionId, BRITANNICA_CORPUS_ID],
    );
    return Number((result as mysql.ResultSetHeader).affectedRows || 0) > 0;
  });
}
