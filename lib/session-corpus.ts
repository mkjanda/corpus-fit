import {
  corpusHasProjectedChunks,
  countProjectedChunks,
  isDatabaseConfigured,
  listCorporaForSession,
  loadDocumentsForCorpus,
  pruneExpiredSessionCorpora,
  touchCorpusAccess,
  type CorpusDocumentRow,
  type CorpusRow,
} from "@/lib/db";
import { encoderExists, isLegacyEncoder } from "@/lib/encoder-artifacts";
import { isProtectedCorpusId } from "@/lib/corpus-sources";
import { readSessionId } from "@/lib/session";

export type RestoredDocument = {
  id: number;
  filename: string;
  pageCount: number;
};

export type RestoredCorpus = {
  corpusId: number;
  documents: RestoredDocument[];
  pageCount: number;
  documentCount: number;
  trained: boolean;
  readyToTrain: boolean;
  readyToAsk: boolean;
  chunkCount?: number;
  legacyEncoder?: boolean;
};

export type SessionRestoreState = {
  ok: true;
  hasSession: boolean;
  corpus: RestoredCorpus | null;
};

export type SessionCorpusDeps = {
  isDatabaseConfigured: () => boolean;
  pruneExpiredSessionCorpora: () => Promise<number[]>;
  listCorporaForSession: (sessionId: string) => Promise<CorpusRow[]>;
  loadDocumentsForCorpus: (corpusId: number) => Promise<CorpusDocumentRow[]>;
  corpusHasProjectedChunks: (corpusId: number) => Promise<boolean>;
  encoderExists: (corpusId: number) => boolean;
  touchCorpusAccess: (corpusId: number, sessionId: string) => Promise<boolean>;
  countProjectedChunks?: (corpusId: number) => Promise<number>;
  isLegacyEncoder?: (corpusId: number) => boolean;
};

const liveDeps: SessionCorpusDeps = {
  isDatabaseConfigured,
  pruneExpiredSessionCorpora: () => pruneExpiredSessionCorpora(),
  listCorporaForSession,
  loadDocumentsForCorpus,
  corpusHasProjectedChunks,
  encoderExists,
  touchCorpusAccess,
  countProjectedChunks,
  isLegacyEncoder,
};

let activeDeps: SessionCorpusDeps = liveDeps;

/** Test-only override so GET restore can run without MariaDB. */
export function setSessionCorpusDepsForTests(deps: SessionCorpusDeps | null): void {
  activeDeps = deps ?? liveDeps;
}

function emptyState(hasSession: boolean): SessionRestoreState {
  return { ok: true, hasSession, corpus: null };
}

function pageTotal(documents: RestoredDocument[]): number {
  return documents.reduce((sum, doc) => sum + Math.max(0, doc.pageCount), 0);
}

export async function restoreSessionCorpus(
  sessionId: string | undefined,
  deps: SessionCorpusDeps = activeDeps,
): Promise<SessionRestoreState> {
  if (!sessionId) {
    return emptyState(false);
  }
  if (!deps.isDatabaseConfigured()) {
    return emptyState(true);
  }

  try {
    await deps.pruneExpiredSessionCorpora();
  } catch {
    // Restore still proceeds; a later request can retry cleanup.
  }

  let corpora: CorpusRow[] = [];
  try {
    corpora = await deps.listCorporaForSession(sessionId);
  } catch {
    return emptyState(true);
  }

  const owned = corpora.find(
    (row) =>
      row.session_id === sessionId &&
      Number.isInteger(row.id) &&
      row.id >= 1 &&
      !isProtectedCorpusId(row.id),
  );
  if (!owned) {
    return emptyState(true);
  }

  let documents: CorpusDocumentRow[] = [];
  try {
    documents = await deps.loadDocumentsForCorpus(owned.id);
  } catch {
    documents = [];
  }

  const restoredDocuments: RestoredDocument[] = documents.map((row) => ({
    id: Number(row.id),
    filename: String(row.filename),
    pageCount: Number(row.page_count) || 0,
  }));

  let projected = false;
  let chunkCount: number | undefined;
  try {
    if (deps.countProjectedChunks) {
      chunkCount = await deps.countProjectedChunks(owned.id);
      projected = chunkCount > 0;
    } else {
      projected = await deps.corpusHasProjectedChunks(owned.id);
    }
  } catch {
    projected = false;
  }
  const trained = projected || deps.encoderExists(owned.id);

  try {
    await deps.touchCorpusAccess(owned.id, sessionId);
  } catch {
    // last_access refresh is best-effort after a successful load.
  }

  return {
    ok: true,
    hasSession: true,
    corpus: {
      corpusId: owned.id,
      documents: restoredDocuments,
      pageCount: pageTotal(restoredDocuments),
      documentCount: restoredDocuments.length,
      trained,
      readyToTrain: restoredDocuments.length > 0 && !trained,
      readyToAsk: trained,
      ...(trained && chunkCount ? { chunkCount } : {}),
      ...(trained && deps.isLegacyEncoder?.(owned.id) ? { legacyEncoder: true } : {}),
    },
  };
}

export async function handleSessionGet(
  request?: Request,
  deps: SessionCorpusDeps = activeDeps,
): Promise<SessionRestoreState> {
  const sessionId = await readSessionId(request);
  return restoreSessionCorpus(sessionId, deps);
}
