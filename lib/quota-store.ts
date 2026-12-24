import { mkdir, readFile, writeFile } from "fs/promises";
import path from "path";
import { QUESTION_DAILY_LIMIT, utcDateKey } from "@/lib/limits";

type QuotaRecord = {
  date: string;
  count: number;
};

type QuotaFile = Record<string, QuotaRecord>;

const STORE_PATH = path.join(process.cwd(), "var", "question-quota.json");

let writeChain: Promise<void> = Promise.resolve();

async function readStore(): Promise<QuotaFile> {
  try {
    const raw = await readFile(STORE_PATH, "utf8");
    const parsed = JSON.parse(raw) as QuotaFile;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

async function writeStore(store: QuotaFile): Promise<void> {
  await mkdir(path.dirname(STORE_PATH), { recursive: true });
  await writeFile(STORE_PATH, JSON.stringify(store, null, 2), "utf8");
}

function recordFor(store: QuotaFile, sessionId: string, date: string): QuotaRecord {
  const existing = store[sessionId];
  if (!existing || existing.date !== date) {
    return { date, count: 0 };
  }
  return existing;
}

export type QuotaSnapshot = {
  date: string;
  used: number;
  limit: number;
  remaining: number;
};

export async function readQuota(sessionId: string): Promise<QuotaSnapshot> {
  const date = utcDateKey();
  const store = await readStore();
  const record = recordFor(store, sessionId, date);
  return {
    date,
    used: record.count,
    limit: QUESTION_DAILY_LIMIT,
    remaining: Math.max(0, QUESTION_DAILY_LIMIT - record.count),
  };
}

export async function consumeQuestion(sessionId: string): Promise<QuotaSnapshot> {
  const date = utcDateKey();
  let snapshot: QuotaSnapshot | undefined;
  writeChain = writeChain.then(async () => {
    const store = await readStore();
    const record = recordFor(store, sessionId, date);
    if (record.count >= QUESTION_DAILY_LIMIT) {
      snapshot = {
        date,
        used: record.count,
        limit: QUESTION_DAILY_LIMIT,
        remaining: 0,
      };
      return;
    }
    record.count += 1;
    store[sessionId] = record;
    await writeStore(store);
    snapshot = {
      date,
      used: record.count,
      limit: QUESTION_DAILY_LIMIT,
      remaining: Math.max(0, QUESTION_DAILY_LIMIT - record.count),
    };
  });
  await writeChain;
  if (!snapshot) {
    throw new Error("quota update failed");
  }
  return snapshot;
}
