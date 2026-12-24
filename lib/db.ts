import mysql from "mysql2/promise";

export type CorpusRow = {
  id: number;
  session_id: string | null;
  last_access: Date | null;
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

/** Lists corpora for a session. Returns [] when the database is not configured. */
export async function listCorporaForSession(
  sessionId: string,
): Promise<CorpusRow[]> {
  if (!isDatabaseConfigured()) {
    return [];
  }
  return withConnection(async (conn) => {
    const [rows] = await conn.query(
      "SELECT id, session_id, last_access FROM corpus WHERE session_id = ?",
      [sessionId],
    );
    return rows as CorpusRow[];
  });
}
