import type { LogLevel } from "./log";

export type EmbeddingProgressState = {
  active: boolean;
  completed: number;
  total: number;
  filename: string | null;
  estimated: boolean;
};

export const EMPTY_EMBEDDING_PROGRESS: EmbeddingProgressState = {
  active: false,
  completed: 0,
  total: 0,
  filename: null,
  estimated: false,
};

export type TrainStreamEvent = {
  type?: string;
  level?: LogLevel;
  stage?: string;
  message?: string;
  percent?: number;
  completed?: number;
  total?: number;
  estimated?: boolean;
  filename?: string;
  corpus_id?: number;
  document_count?: number;
  chunk_count?: number;
  elapsed_ms?: number;
  reconstruction_loss?: number;
  stats?: Record<string, unknown>;
  duplicates?: unknown;
};

export type DuplicateReport = {
  totalChunks: number;
  removedChunks: number;
  exactChunks: number;
  nearChunks: number;
  skippedDocuments: number;
};

function countOf(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? Math.trunc(value)
    : null;
}

/** Read the duplicate-chunk report attached to a training event. */
export function parseDuplicateReport(value: unknown): DuplicateReport | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const raw = value as Record<string, unknown>;
  const totalChunks = countOf(raw.total_chunks);
  const removedChunks = countOf(raw.removed_chunks);
  if (totalChunks === null || removedChunks === null || removedChunks > totalChunks) {
    return null;
  }
  return {
    totalChunks,
    removedChunks,
    exactChunks: countOf(raw.exact_chunks) ?? 0,
    nearChunks: countOf(raw.near_chunks) ?? 0,
    skippedDocuments: countOf(raw.skipped_documents) ?? 0,
  };
}

/** Describe how many duplicate chunks were skipped before embedding. */
export function formatDuplicateReport(report: DuplicateReport): string {
  const n = (value: number) => value.toLocaleString("en-US");
  if (report.removedChunks === 0) {
    return `No duplicate chunks found in ${n(report.totalChunks)} ${report.totalChunks === 1 ? "chunk" : "chunks"}.`;
  }
  const share = report.totalChunks > 0 ? (report.removedChunks / report.totalChunks) * 100 : 0;
  const percent = share > 0 && share < 1 ? "<1" : String(Math.round(share));
  const unit = report.removedChunks === 1 ? "duplicate chunk" : "duplicate chunks";
  let text =
    `Removed ${n(report.removedChunks)} ${unit} of ${n(report.totalChunks)} (${percent}%) before embedding: ` +
    `${n(report.exactChunks)} exact, ${n(report.nearChunks)} near.`;
  if (report.skippedDocuments > 0) {
    text += ` ${n(report.skippedDocuments)} fully duplicated ${report.skippedDocuments === 1 ? "document was" : "documents were"} skipped.`;
  }
  return text;
}

export const EMBEDDING_JOB_BUSY_MESSAGE =
  "Another embedding job is already running for this browser session or network. " +
  "Wait for it to finish, or close the tab running it, and then try again.";

/** Message for a training request that did not start a progress stream. */
export function trainStartErrorMessage(
  status: number,
  payload: { error?: unknown } | null | undefined,
  label: string,
): string {
  const error = typeof payload?.error === "string" ? payload.error : "";
  if (status === 409) {
    return error || EMBEDDING_JOB_BUSY_MESSAGE;
  }
  if (status === 429 && !error) {
    return (
      "The server is busy with another training or crawl job. " +
      "Wait for it to finish and try again."
    );
  }
  return error || `${label} failed with HTTP ${status}.`;
}

/**
 * Abort a training request when the page is closed or navigated away from,
 * so the server stops the embedding job.
 */
export function abortOnPageHide(
  controller: AbortController,
  target: Pick<EventTarget, "addEventListener" | "removeEventListener"> = window,
): () => void {
  const abort = () => controller.abort();
  target.addEventListener("pagehide", abort);
  return () => {
    target.removeEventListener("pagehide", abort);
    controller.abort();
  };
}

export function parseTrainStreamLine(line: string): TrainStreamEvent | null {
  const trimmed = line.trim();
  if (!trimmed) {
    return null;
  }
  return JSON.parse(trimmed) as TrainStreamEvent;
}

export function isHeartbeatEvent(event: TrainStreamEvent): boolean {
  return event.type === "heartbeat";
}

export function isEmbeddingProgressEvent(
  event: TrainStreamEvent,
): event is TrainStreamEvent & { completed: number; total: number } {
  return (
    event.type === "progress" &&
    event.stage === "embedding" &&
    typeof event.completed === "number" &&
    Number.isFinite(event.completed) &&
    typeof event.total === "number" &&
    Number.isFinite(event.total) &&
    event.total > 0
  );
}

export function shouldLogTrainEvent(event: TrainStreamEvent): boolean {
  if (isHeartbeatEvent(event) || isEmbeddingProgressEvent(event)) {
    return false;
  }
  return Boolean(event.message);
}

/** The long fit-statistics summary belongs in the log, not the progress label. */
export function isTrainStatsSummary(event: TrainStreamEvent): boolean {
  return event.type === "log" && Boolean(event.stats);
}

export function embeddingProgressPercent(completed: number, total: number): number {
  if (!Number.isFinite(total) || total <= 0) {
    return 0;
  }
  const clamped = Math.max(0, Math.min(total, Number.isFinite(completed) ? completed : 0));
  return Math.round((clamped / total) * 100);
}

export function formatEmbeddingProgressLabel(
  completed: number,
  total: number,
  estimated = false,
): string {
  const safeTotal = Math.max(0, Math.trunc(total));
  const safeCompleted = Math.max(0, Math.min(safeTotal, Math.trunc(completed)));
  const pct = embeddingProgressPercent(safeCompleted, safeTotal);
  const unit = safeTotal === 1 && !estimated ? "chunk" : "chunks";
  const totalText = `${estimated ? "~" : ""}${safeTotal.toLocaleString("en-US")}`;
  return `Embedded ${safeCompleted.toLocaleString("en-US")} / ${totalText} ${unit} · ${pct}%`;
}

export type EmbeddingProgressStore = {
  getSnapshot: () => EmbeddingProgressState;
  subscribe: (listener: () => void) => () => void;
  update: (
    completed: number,
    total: number,
    filename?: string | null,
    estimated?: boolean,
  ) => void;
  flush: () => void;
  reset: () => void;
};

type ScheduleFn = (cb: () => void) => number;
type CancelFn = (id: number) => void;

/**
 * Coalesced store for per-chunk embedding progress.
 *
 * Updates arriving faster than one animation frame are merged before notifying
 * subscribers so only the progress bar re-renders (at most once per frame) and
 * the rest of the page stays idle during large embedding runs.
 */
export function createEmbeddingProgressStore(options?: {
  scheduleFrame?: ScheduleFn;
  cancelFrame?: CancelFn;
}): EmbeddingProgressStore {
  const scheduleFrame: ScheduleFn =
    options?.scheduleFrame ??
    ((cb) =>
      typeof requestAnimationFrame === "function"
        ? requestAnimationFrame(cb)
        : (setTimeout(cb, 16) as unknown as number));
  const cancelFrame: CancelFn =
    options?.cancelFrame ??
    ((id) => {
      if (typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(id);
      } else {
        clearTimeout(id);
      }
    });

  let snapshot: EmbeddingProgressState = EMPTY_EMBEDDING_PROGRESS;
  let pending: EmbeddingProgressState | null = null;
  let frameId: number | null = null;
  const listeners = new Set<() => void>();

  const emit = () => {
    for (const listener of listeners) {
      listener();
    }
  };

  const commit = (next: EmbeddingProgressState) => {
    if (
      snapshot.active === next.active &&
      snapshot.completed === next.completed &&
      snapshot.total === next.total &&
      snapshot.filename === next.filename &&
      snapshot.estimated === next.estimated
    ) {
      return;
    }
    snapshot = next;
    emit();
  };

  const flush = () => {
    if (frameId !== null) {
      cancelFrame(frameId);
      frameId = null;
    }
    if (pending !== null) {
      const next = pending;
      pending = null;
      commit(next);
    }
  };

  const update = (
    completed: number,
    total: number,
    filename?: string | null,
    estimated?: boolean,
  ) => {
    if (!Number.isFinite(total) || total <= 0) {
      return;
    }
    const clamped = Math.max(0, Math.min(total, Math.trunc(completed)));
    pending = {
      active: true,
      completed: clamped,
      total: Math.trunc(total),
      filename: filename ?? snapshot.filename ?? null,
      estimated: Boolean(estimated),
    };
    if (frameId === null) {
      frameId = scheduleFrame(() => {
        frameId = null;
        if (pending !== null) {
          const next = pending;
          pending = null;
          commit(next);
        }
      });
    }
  };

  const reset = () => {
    if (frameId !== null) {
      cancelFrame(frameId);
      frameId = null;
    }
    pending = null;
    commit(EMPTY_EMBEDDING_PROGRESS);
  };

  return {
    getSnapshot: () => snapshot,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    update,
    flush,
    reset,
  };
}
