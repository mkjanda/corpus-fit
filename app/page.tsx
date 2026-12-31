"use client";

import { DragEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";
import AnswerMarkdown from "@/app/components/AnswerMarkdown";
import AskElapsedTimer from "@/app/components/AskElapsedTimer";
import DeveloperLog from "@/app/components/DeveloperLog";
import EmbeddingProgressBar from "@/app/components/EmbeddingProgressBar";
import { ASK_ELAPSED_TICK_MS, elapsedAskSeconds } from "@/lib/ask-timer";
import { withBasePath } from "@/lib/base-path";
import {
  FILE_INPUT_ACCEPT,
  PAGE_LIMIT,
  PAGE_USAGE_TTL_DAYS,
  QUESTION_DAILY_LIMIT,
  UNSUPPORTED_FILE_MESSAGE,
  canAskQuestion,
  countPdfPagesFromBytes,
  estimatePagesFromText,
  extensionOf,
  isAcceptedFilename,
  isOverPageLimit,
  overAllowanceMessage,
  pageAllowance,
  remainingQuestions,
  toPageUsage,
  totalPages,
  utcDateKey,
  type PageMethod,
  type PageUsage,
} from "@/lib/limits";
import {
  BRITANNICA_CORPUS_ID,
  BRITANNICA_CORPUS_LABEL,
  isProtectedCorpusId,
  type CorpusSource,
} from "@/lib/corpus-sources";
import {
  CRAWL_PAGE_LIMIT,
  DEFAULT_CRAWL_MAX_PAGES,
  crawledPageToFile,
  summarizeSkippedUrls,
  validateCrawlUrl,
  type CrawlResponse,
} from "@/lib/crawl";
import {
  CHUNK_SIZE_NOTE,
  CHUNK_SIZE_OPTIONS,
  DEFAULT_CHUNK_SIZE,
  DEFAULT_DOCUMENT_TYPE,
  DOCUMENT_TYPE_OPTIONS,
  DOCUMENT_TYPE_PRESETS,
  chunkWindowSummary,
  type ChunkSize,
  type DocumentType,
} from "@/lib/document-types";
import { claudeModelLabel, toClaudeHealth, type ClaudeHealth } from "@/lib/claude-models";
import type { LogEntry, LogLevel } from "@/lib/log";
import { formatRetrievalStages, retrievalStatsLogs } from "@/lib/ask-answer";
import {
  buildChunkNotice,
  parseChunkCounts,
  pcaThresholdExplanation,
  resolvePcaChunkThreshold,
  type ChunkCounts,
} from "@/lib/chunk-notice";
import {
  abortOnPageHide,
  createEmbeddingProgressStore,
  formatDuplicateReport,
  parseDuplicateReport,
  type DuplicateReport,
  trainStartErrorMessage,
  isEmbeddingProgressEvent,
  isHeartbeatEvent,
  isTrainStatsSummary,
  parseTrainStreamLine,
  shouldLogTrainEvent,
  type EmbeddingProgressStore,
} from "@/lib/train-stream";

type Health = {
  python: {
    reachable: boolean;
    detail: string;
    embeddingDim: number;
    embeddingProvider: "voyage" | "qwen" | "stub";
    embeddingModel: string;
    voyage: {
      configured: boolean;
      model: string;
      outputDimension: number | null;
      projectName: string | null;
      projectId: string | null;
    };
    qwenReachable: boolean;
    qwenChatModel: string | null;
    claude: ClaudeHealth;
    database: { reachable: boolean; detail: string };
    pcaChunkThreshold?: number;
  };
  database: { reachable: boolean; detail: string };
};

type PendingFile = {
  id: string;
  file: File;
  pages: number;
  method: PageMethod;
  detail: string;
  trained: boolean;
  documentType: DocumentType;
  chunkSize: ChunkSize;
  sourceUrl?: string;
  restored?: boolean;
  characters?: number;
};

type ChunkPreview = { characters?: number; chunkCounts: ChunkCounts | null };

type SessionRestoreResponse = {
  ok?: boolean;
  hasSession?: boolean;
  corpus?: {
    corpusId: number;
    documents: Array<{ id: number; filename: string; pageCount: number }>;
    pageCount: number;
    documentCount: number;
    trained: boolean;
    readyToTrain: boolean;
    readyToAsk: boolean;
    chunkCount?: number;
    legacyEncoder?: boolean;
  } | null;
};

function restoredDocumentToPending(doc: {
  id: number;
  filename: string;
  pageCount: number;
}): PendingFile {
  const file = new File([], doc.filename);
  return {
    id: `restored-${doc.id}`,
    file,
    pages: doc.pageCount,
    method: "character-estimate",
    detail: `${doc.pageCount} page${doc.pageCount === 1 ? "" : "s"} restored from the saved collection.`,
    trained: true,
    documentType: DEFAULT_DOCUMENT_TYPE,
    chunkSize: DEFAULT_CHUNK_SIZE,
    restored: true,
  };
}

type Quota = {
  date: string;
  used: number;
  limit: number;
  remaining: number;
};

type Hit = {
  chunk_id: number;
  similarity_32?: number | null;
  similarity_1500: number;
  similarity_256: number;
  body: string;
};

const QUOTA_STORAGE_KEY = "corpusfit.question-quota";

function readStoredQuota(): Quota | null {
  try {
    const raw = localStorage.getItem(QUOTA_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Quota;
    if (parsed.date !== utcDateKey()) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function writeStoredQuota(quota: Quota) {
  localStorage.setItem(QUOTA_STORAGE_KEY, JSON.stringify(quota));
}

const LARGE_LOCAL_TEXT_BYTES = 2 * 1024 * 1024;

async function inspectLocally(file: File): Promise<PendingFile> {
  const ext = extensionOf(file.name);
  if (ext === ".pdf") {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const pages = countPdfPagesFromBytes(bytes);
    if (pages) {
      return {
        id: `${file.name}-${file.size}-${file.lastModified}`,
        file,
        pages,
        method: "pdf-pages",
        detail: `${pages} PDF page${pages === 1 ? "" : "s"} counted in the browser.`,
        trained: false,
        documentType: DEFAULT_DOCUMENT_TYPE,
        chunkSize: DEFAULT_CHUNK_SIZE,
      };
    }
  }
  const estimateFromSize =
    ext === ".pdf" || ext === ".docx" || file.size > LARGE_LOCAL_TEXT_BYTES;
  const pages = estimateFromSize
    ? file.size === 0
      ? 0
      : Math.max(1, Math.ceil(file.size / 3000))
    : estimatePagesFromText(await file.text());
  return {
    id: `${file.name}-${file.size}-${file.lastModified}`,
    file,
    pages,
    method: "character-estimate",
    detail:
      estimateFromSize
        ? `Estimated ${pages} page${pages === 1 ? "" : "s"} from file size until the server recounts.`
        : `Estimated ${pages} page${pages === 1 ? "" : "s"} at 3,000 characters per page.`,
    trained: false,
    documentType: DEFAULT_DOCUMENT_TYPE,
    chunkSize: DEFAULT_CHUNK_SIZE,
  };
}

export default function HomePage() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const logId = useRef(0);
  const booted = useRef(false);
  const usageRequest = useRef(0);
  const embeddingProgressStoreRef = useRef<EmbeddingProgressStore | null>(null);
  if (embeddingProgressStoreRef.current === null) {
    embeddingProgressStoreRef.current = createEmbeddingProgressStore();
  }
  const embeddingProgressStore = embeddingProgressStoreRef.current;
  const [files, setFiles] = useState<PendingFile[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [crawlUrl, setCrawlUrl] = useState("");
  const [crawlSameDomain, setCrawlSameDomain] = useState(true);
  const [crawlMaxPages, setCrawlMaxPages] = useState(DEFAULT_CRAWL_MAX_PAGES);
  const [crawling, setCrawling] = useState(false);
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState(0);
  const [progressMessage, setProgressMessage] = useState("No training run yet.");
  const [trainedCorpusId, setTrainedCorpusId] = useState<number | null>(null);
  const [pageUsage, setPageUsage] = useState<PageUsage>({
    used: 0,
    limit: PAGE_LIMIT,
    remaining: PAGE_LIMIT,
    ttlDays: PAGE_USAGE_TTL_DAYS,
    corpusIds: [],
  });
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [clearError, setClearError] = useState("");
  const [collectionDirty, setCollectionDirty] = useState(false);
  const [trainedChunkCount, setTrainedChunkCount] = useState<number | null>(null);
  const [legacyEncoder, setLegacyEncoder] = useState(false);
  const [chunkPreviews, setChunkPreviews] = useState<Map<File, ChunkPreview>>(() => new Map());
  const [corpusSource, setCorpusSource] = useState<CorpusSource>("user");
  const [answeredSourceLabel, setAnsweredSourceLabel] = useState<string | null>(null);
  const [answeredModel, setAnsweredModel] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askElapsedSeconds, setAskElapsedSeconds] = useState(0);
  const askStartedAt = useRef<number | null>(null);
  const [answer, setAnswer] = useState("");
  const [answerIsMarkdown, setAnswerIsMarkdown] = useState(false);
  const [hits, setHits] = useState<Hit[]>([]);
  const [hitEmbeddingDim, setHitEmbeddingDim] = useState<number | null>(null);
  const [askError, setAskError] = useState("");
  const [trainError, setTrainError] = useState("");
  const [duplicateReport, setDuplicateReport] = useState<DuplicateReport | null>(null);
  const [fileError, setFileError] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [quota, setQuota] = useState<Quota>({
    date: utcDateKey(),
    used: 0,
    limit: QUESTION_DAILY_LIMIT,
    remaining: QUESTION_DAILY_LIMIT,
  });
  const [verbosity, setVerbosity] = useState<LogLevel>("info");
  const [log, setLog] = useState<LogEntry[]>([]);

  const pendingFiles = useMemo(() => files.filter((item) => !item.trained), [files]);
  const pageTotal = useMemo(() => totalPages(files.map((item) => item.pages)), [files]);
  const usedPages = pageUsage.used;
  const allowance = useMemo(() => pageAllowance(usedPages, files), [usedPages, files]);
  const overLimit = isOverPageLimit(allowance.total);
  const ownedCorpusId =
    [trainedCorpusId, ...pageUsage.corpusIds].find(
      (id): id is number => typeof id === "number" && id > 0 && !isProtectedCorpusId(id),
    ) ?? null;
  const questionsLeft = remainingQuestions(quota.used, quota.limit);
  const pcaThreshold = resolvePcaChunkThreshold(health?.python.pcaChunkThreshold);
  const chunkNotice = buildChunkNotice({
    pending: pendingFiles.map((item) => {
      const preview = chunkPreviews.get(item.file);
      return preview ? { ...item, ...preview, characters: preview.characters ?? item.characters } : item;
    }),
    trainedCount: trainedChunkCount,
    trained: Boolean(trainedCorpusId),
    legacy: legacyEncoder,
    threshold: pcaThreshold,
  });
  const isBritannica = corpusSource === "britannica";
  const canAskNow = isBritannica
    ? true
    : Boolean(trainedCorpusId) && pendingFiles.length === 0 && !collectionDirty;

  function selectCorpusSource(nextSource: CorpusSource) {
    if (nextSource === corpusSource) {
      return;
    }
    setCorpusSource(nextSource);
    setAskError("");
    append(
      "info",
      "ask",
      nextSource === "britannica"
        ? `Query source switched to ${BRITANNICA_CORPUS_LABEL} (corpus #${BRITANNICA_CORPUS_ID}, read-only).`
        : trainedCorpusId
          ? `Query source switched to My documents (collection #${trainedCorpusId}).`
          : "Query source switched to My documents.",
    );
  }

  function append(level: LogLevel, source: string, message: string) {
    logId.current += 1;
    const entry: LogEntry = {
      id: logId.current,
      ts: new Date().toISOString(),
      level,
      source,
      message,
    };
    setLog((prev) => [...prev, entry]);
  }

  async function refreshPageUsage() {
    const requestId = ++usageRequest.current;
    try {
      const response = await fetch(withBasePath("/api/page-usage"), { cache: "no-store" });
      const usage = response.ok ? toPageUsage(await response.json()) : null;
      if (requestId !== usageRequest.current) {
        return;
      }
      if (usage) {
        setPageUsage(usage);
      } else {
        append("debug", "pages", "Page usage is unavailable.");
      }
    } catch {
      append("debug", "pages", "Page usage is unavailable.");
    }
  }

  function allowanceFor(items: PendingFile[]) {
    return pageAllowance(usedPages, items);
  }

  useEffect(() => {
    const onFocus = () => void refreshPageUsage();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!asking) {
      askStartedAt.current = null;
      setAskElapsedSeconds(0);
      return;
    }
    const started = askStartedAt.current ?? Date.now();
    askStartedAt.current = started;
    const tick = () => setAskElapsedSeconds(elapsedAskSeconds(started, Date.now()));
    tick();
    const timerId = window.setInterval(tick, ASK_ELAPSED_TICK_MS);
    return () => window.clearInterval(timerId);
  }, [asking]);

  useEffect(() => {
    if (booted.current) {
      return;
    }
    booted.current = true;
    const stored = readStoredQuota();
    if (stored) {
      setQuota(stored);
    }
    append("debug", "session", "Opening CorpusFit and requesting a session cookie.");
    fetch(withBasePath("/api/session"), { method: "POST" })
      .then(() => append("debug", "session", "Session cookie is ready."))
      .then(() => fetch(withBasePath("/api/session")))
      .then((res) => res.json())
      .then((data: SessionRestoreResponse) => {
        const corpus = data.corpus;
        if (!corpus || !Array.isArray(corpus.documents) || corpus.documents.length === 0) {
          append("debug", "session", "No saved collection was found for this session.");
          return;
        }
        const restored = corpus.documents.map(restoredDocumentToPending);
        if (!corpus.trained) {
          for (const item of restored) {
            item.trained = false;
          }
        }
        setFiles((prev) => (prev.length === 0 ? restored : prev));
        if (corpus.trained) {
          setTrainedCorpusId(corpus.corpusId);
          setTrainedChunkCount(typeof corpus.chunkCount === "number" ? corpus.chunkCount : null);
          setLegacyEncoder(Boolean(corpus.legacyEncoder));
          setCollectionDirty(false);
          setProgress(100);
          setProgressMessage(
            `Collection ${corpus.corpusId} restored (${corpus.documentCount} document${
              corpus.documentCount === 1 ? "" : "s"
            }, ${corpus.pageCount} page${corpus.pageCount === 1 ? "" : "s"}).`,
          );
        }
        append(
          "info",
          "session",
          corpus.readyToAsk
            ? `Restored collection ${corpus.corpusId} with ${corpus.documentCount} document${
                corpus.documentCount === 1 ? "" : "s"
              } (${corpus.pageCount} pages). Ready to ask.`
            : `Restored collection ${corpus.corpusId} with ${corpus.documentCount} document${
                corpus.documentCount === 1 ? "" : "s"
              } (${corpus.pageCount} pages). Training is not finished yet.`,
        );
      })
      .catch(() => append("warn", "session", "Session request failed."))
      .finally(() => void refreshPageUsage());
    fetch(withBasePath("/api/health"))
      .then((res) => res.json())
      .then((data: Health) => {
        setHealth(data);
        append(
          data.python.reachable ? "info" : "error",
          "health",
          data.python.reachable
            ? "Python service is reachable."
            : `Python service is not reachable (${data.python.detail}).`,
        );
        if (data.python.reachable && data.python.embeddingProvider === "voyage") {
          const projectParts = [
            data.python.voyage.projectName,
            data.python.voyage.projectId ? `(${data.python.voyage.projectId})` : null,
          ].filter(Boolean);
          const projectLabel = projectParts.length > 0 ? ` · project ${projectParts.join(" ")}` : "";
          append(
            "info",
            "health",
            `Voyage AI embeddings active: ${data.python.embeddingModel} (${data.python.embeddingDim}-d${projectLabel}).`,
          );
          if (!data.python.claude?.configured) {
            append(
              data.python.qwenReachable ? "info" : "warn",
              "health",
              data.python.qwenReachable
                ? `Local Qwen chat is reachable (${data.python.qwenChatModel || "qwen3:14b"}).`
                : "Local Qwen chat is not reachable; retrieval still uses Voyage embeddings and answers will show retrieved passages.",
            );
          }
        } else {
          append(
            data.python.qwenReachable ? "info" : "warn",
            "health",
            data.python.qwenReachable
              ? "Local Qwen is reachable."
              : "Local Qwen is not reachable; stub embeddings will be used if you train.",
          );
        }
        if (data.python.reachable && data.python.claude?.configured) {
          append("info", "health", `Claude answers active: ${data.python.claude.model}.`);
        }
        append(
          data.database.reachable ? "info" : "error",
          "health",
          data.database.reachable
            ? "MariaDB is reachable."
            : `MariaDB is not reachable (${data.database.detail}).`,
        );
      })
      .catch(() => {
        setHealth({
          python: {
            reachable: false,
            detail: "health check failed",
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
            database: { reachable: false, detail: "health check failed" },
          },
          database: { reachable: false, detail: "health check failed" },
        });
        append("error", "health", "Health check failed.");
      });
    fetch(withBasePath("/api/quota"))
      .then((res) => res.json())
      .then((data: Quota) => {
        setQuota(data);
        writeStoredQuota(data);
        append(
          "info",
          "quota",
          `${data.used} of ${data.limit} questions used today (${data.date} UTC).`,
        );
      })
      .catch(() => append("warn", "quota", "Could not load the daily question count."));
    // Run once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function loadChunkCounts(items: PendingFile[]) {
    const targets = items.filter((item) => !item.trained && !item.restored);
    if (targets.length === 0 || isOverPageLimit(allowanceFor(targets).total)) {
      return;
    }
    try {
      const form = new FormData();
      for (const item of targets) {
        form.append("files", item.file, item.file.name);
      }
      const response = await fetch(withBasePath("/api/chunk-counts"), { method: "POST", body: form });
      if (!response.ok) {
        append("debug", "chunks", "Chunk preview unavailable; estimating from document length.");
        return;
      }
      const payload = (await response.json()) as {
        files?: Array<{ characters?: number | null; chunk_counts?: unknown }>;
      };
      const counts = new Map<File, ChunkPreview>();
      targets.forEach((item, index) => {
        const row = payload.files?.[index];
        if (row) {
          counts.set(item.file, {
            characters: typeof row.characters === "number" ? row.characters : undefined,
            chunkCounts: parseChunkCounts(row.chunk_counts),
          });
        }
      });
      setChunkPreviews((prev) => new Map([...prev, ...counts]));
    } catch {
      append("debug", "chunks", "Chunk preview unavailable; estimating from document length.");
    }
  }

  async function addFiles(list: FileList | File[]) {
    const incoming = Array.from(list);
    if (incoming.length === 0) {
      return;
    }
    setFileError("");
    const accepted: PendingFile[] = [];
    for (const file of incoming) {
      if (!isAcceptedFilename(file.name)) {
        append("error", "upload", `Rejected ${file.name}: unsupported type.`);
        setFileError(UNSUPPORTED_FILE_MESSAGE);
        continue;
      }
      const inspected = await inspectLocally(file);
      accepted.push(inspected);
      append("info", "upload", `Added ${file.name} (${inspected.pages} pages, ${inspected.method}).`);
      append("debug", "upload", inspected.detail);
    }
    if (accepted.length === 0) {
      return;
    }

    const next = [...files, ...accepted];
    const localTotal = totalPages(next.map((item) => item.pages));
    append("debug", "pages", `Local page total is ${localTotal} of ${PAGE_LIMIT}.`);

    try {
      const form = new FormData();
      for (const item of next) {
        form.append("files", item.file, item.file.name);
      }
      const started = performance.now();
      const response = await fetch(withBasePath("/api/pages"), { method: "POST", body: form });
      const payload = await response.json();
      const elapsed = Math.round(performance.now() - started);
      if (!response.ok) {
        append("warn", "pages", payload.error || "Server page count failed; using local estimates.");
      } else {
        const byName = new Map<
          string,
          { pages: number; method: PageMethod; detail: string; characters?: number }
        >();
        for (const row of payload.files || []) {
          byName.set(row.filename, row);
        }
        for (let i = 0; i < next.length; i += 1) {
          const server = byName.get(next[i].file.name);
          if (server && !next[i].restored) {
            next[i] = {
              ...next[i],
              pages: server.pages,
              method: server.method,
              detail: server.detail,
              characters: next[i].characters || server.characters || undefined,
            };
          }
        }
        append(
          "info",
          "pages",
          trainedCorpusId
            ? `Server page count for the combined collection: ${payload.total_pages} of ${PAGE_LIMIT} in ${elapsed} ms.`
            : `Server page count: ${payload.total_pages} of ${PAGE_LIMIT} in ${elapsed} ms.`,
        );
      }
    } catch (error) {
      append(
        "warn",
        "pages",
        error instanceof Error
          ? `Server page count unavailable (${error.message}); using local estimates.`
          : "Server page count unavailable; using local estimates.",
      );
    }

    const counted = allowanceFor(next);
    if (isOverPageLimit(counted.total)) {
      append(
        "error",
        "pages",
        `Rejected upload: ${counted.used} used + ${counted.staged} new pages exceeds the ${PAGE_LIMIT}-page limit.`,
      );
      setFileError(overAllowanceMessage(counted.used, counted.staged));
    }
    setFiles(next);
    void loadChunkCounts(next.slice(files.length));
    if (trainedCorpusId) {
      setCollectionDirty(true);
      append(
        "info",
        "upload",
        `Collection ${trainedCorpusId} is still trained. New files wait for an incremental train.`,
      );
    }
  }

  function removeFile(id: string) {
    const target = files.find((item) => item.id === id);
    if (target?.trained) {
      setFileError("Trained documents stay in this collection. Add more files and train incrementally.");
      append("warn", "upload", `Kept trained document ${target.file.name}; the finished collection was not cleared.`);
      return;
    }
    const next = files.filter((item) => item.id !== id);
    setFiles(next);
    if (target && chunkPreviews.has(target.file)) {
      setChunkPreviews((prev) => {
        const remaining = new Map(prev);
        remaining.delete(target.file);
        return remaining;
      });
    }
    if (!isOverPageLimit(allowanceFor(next).total)) {
      void loadChunkCounts(next.filter((item) => !chunkPreviews.has(item.file)));
    }
    setFileError("");
    if (trainedCorpusId) {
      setCollectionDirty(next.some((item) => !item.trained));
    }
    if (target) {
      append("info", "upload", `Removed ${target.file.name}.`);
    }
  }

  function setDocumentType(id: string, nextType: DocumentType) {
    const target = files.find((item) => item.id === id);
    if (!target || target.trained || target.documentType === nextType) {
      return;
    }
    setFiles((prev) =>
      prev.map((item) => (item.id === id ? { ...item, documentType: nextType } : item)),
    );
    append(
      "debug",
      "upload",
      `Set ${target.file.name} type to ${chunkWindowSummary(nextType, target.chunkSize)}.`,
    );
  }

  function setChunkSize(id: string, nextSize: ChunkSize) {
    const target = files.find((item) => item.id === id);
    if (!target || target.trained || target.chunkSize === nextSize) {
      return;
    }
    setFiles((prev) =>
      prev.map((item) => (item.id === id ? { ...item, chunkSize: nextSize } : item)),
    );
    append(
      "debug",
      "upload",
      `Set ${target.file.name} chunk size to ${chunkWindowSummary(target.documentType, nextSize)}.`,
    );
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
    void addFiles(event.dataTransfer.files);
  }

  async function onCrawl(event: FormEvent) {
    event.preventDefault();
    if (crawling || training || clearing) {
      return;
    }
    setFileError("");

    let normalizedUrl: string;
    try {
      normalizedUrl = validateCrawlUrl(crawlUrl);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Enter a valid http:// or https:// URL.";
      setFileError(message);
      append("error", "crawl", message);
      return;
    }

    const remainingBudget = Math.max(0, PAGE_LIMIT - allowance.total);
    if (remainingBudget <= 0) {
      const message =
        allowance.staged > 0
          ? `No pages are left of the ${PAGE_LIMIT}-page allowance. Remove staged files before crawling more webpages.`
          : `You have used all ${PAGE_LIMIT} pages of your allowance.`;
      setFileError(message);
      append("error", "crawl", message);
      return;
    }

    const requestedMaxPages = crawlSameDomain
      ? Math.max(1, Math.min(crawlMaxPages || DEFAULT_CRAWL_MAX_PAGES, CRAWL_PAGE_LIMIT))
      : CRAWL_PAGE_LIMIT;

    setCrawling(true);
    append(
      "info",
      "crawl",
      `Crawling ${normalizedUrl} (same-domain=${crawlSameDomain ? "on" : "off"}, maxTextPages=${requestedMaxPages}, budget=${remainingBudget} pages)…`,
    );

    try {
      const response = await fetch(withBasePath("/api/crawl"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url: normalizedUrl,
          crawlSameDomain,
          maxPages: requestedMaxPages,
          remainingPageBudget: remainingBudget,
        }),
      });
      const payload = (await response.json().catch(() => ({}))) as Partial<CrawlResponse> & {
        error?: string;
      };
      if (!response.ok) {
        const message = payload.error || `Crawl failed with HTTP ${response.status}.`;
        setFileError(message);
        append("error", "crawl", message);
        return;
      }

      const engineLabel =
        payload.engine === "playwright"
          ? "Playwright headless Chromium"
          : "HTML fallback parser";
      const pages = payload.pages || [];
      const skipped = payload.skipped || [];
      const crawlErrors = payload.errors || [];

      if (payload.engine === "html-fallback" && payload.fallback_reason) {
        append(
          "warn",
          "crawl",
          `Headless Chromium unavailable (${payload.fallback_reason}); used ${engineLabel}.`,
        );
      }

      append(
        "info",
        "crawl",
        `Extracted ${pages.length} page(s) (${payload.total_estimated_pages ?? 0} est. pages) via ${engineLabel} in ${payload.elapsed_ms ?? 0} ms.`,
      );

      if (payload.crawl_same_domain) {
        append(
          "info",
          "crawl",
          `Same-domain crawl on ${payload.domain || "host"}: ${payload.links_discovered ?? 0} same-domain link(s) discovered, ${payload.links_followed ?? 0} followed.`,
        );
      }

      if (payload.stopped_reason === "page_budget") {
        append(
          "warn",
          "crawl",
          `Crawl stopped at the remaining page allowance (${payload.remaining_page_budget ?? remainingBudget} pages available).`,
        );
      } else if (payload.stopped_reason === "timeout") {
        append("warn", "crawl", "Crawl stopped because the total crawl timeout was reached.");
      } else if (payload.stopped_reason === "max_pages") {
        append(
          "debug",
          "crawl",
          `Crawl reached its limit of ${payload.max_pages ?? requestedMaxPages} pages of text.`,
        );
      }

      if (skipped.length > 0) {
        const summary = summarizeSkippedUrls(skipped);
        const hasSsrf = skipped.some((item) => item.reason.startsWith("ssrf-blocked"));
        append(
          hasSsrf ? "warn" : "debug",
          "crawl",
          `Skipped ${skipped.length} URL(s): ${summary}.`,
        );
      }

      for (const item of crawlErrors) {
        append("warn", "crawl", `Failed to crawl ${item.url}: ${item.error}`);
      }

      if (pages.length === 0) {
        const message =
          payload.stopped_reason === "page_budget"
            ? `Page exceeded the remaining ${payload.remaining_page_budget ?? remainingBudget}-page allowance.`
            : payload.stopped_reason === "max_pages"
              ? `That webpage has more than ${requestedMaxPages} pages of text. Raise Max text pages and try again.`
              : "No readable text could be staged from that URL.";
        setFileError(message);
        append("warn", "crawl", message);
        return;
      }

      const existingNames = new Set(files.map((item) => item.file.name));
      const now = Date.now();
      const staged: PendingFile[] = pages.map((page, index) => {
        const file = crawledPageToFile(page, existingNames);
        const estPages =
          typeof page.estimated_pages === "number" && page.estimated_pages > 0
            ? page.estimated_pages
            : estimatePagesFromText(page.markdown);
        return {
          id: `crawl-${now}-${index}-${file.name}`,
          file,
          pages: estPages,
          method: "character-estimate",
          detail: `Crawled from ${page.url} (${page.characters} chars, estimated ${estPages} page${estPages === 1 ? "" : "s"}).`,
          trained: false,
          documentType: DEFAULT_DOCUMENT_TYPE,
          chunkSize: DEFAULT_CHUNK_SIZE,
          sourceUrl: page.url,
          characters: page.markdown.length,
        };
      });

      const next = [...files, ...staged];
      setFiles(next);
      void loadChunkCounts(staged);
      setCrawlUrl("");

      const counted = allowanceFor(next);
      if (isOverPageLimit(counted.total)) {
        setFileError(overAllowanceMessage(counted.used, counted.staged));
        append("error", "pages", `${counted.total} pages would be used (limit ${PAGE_LIMIT}).`);
      }

      if (trainedCorpusId) {
        setCollectionDirty(true);
        append(
          "info",
          "crawl",
          `Collection ${trainedCorpusId} is still trained. Staged webpage documents wait for an incremental train.`,
        );
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Webpage crawl request failed.";
      setFileError(message);
      append("error", "crawl", message);
    } finally {
      setCrawling(false);
    }
  }

  async function onTrain() {
    if (training || clearing) {
      return;
    }
    setConfirmClear(false);
    setTrainError("");
    if (files.length === 0) {
      setTrainError("Upload at least one document before training.");
      append("error", "train", "Train clicked with an empty file list.");
      return;
    }
    if (overLimit) {
      setTrainError(overAllowanceMessage(allowance.used, allowance.staged));
      append("error", "train", `Train blocked: ${allowance.total} pages exceeds ${PAGE_LIMIT}.`);
      return;
    }

    setTraining(true);
    setProgress(2);
    setProgressMessage("Starting training…");
    embeddingProgressStore.reset();
    setDuplicateReport(null);
    append("info", "train", `Train started for ${files.length} file(s), ${pageTotal} pages.`);
    const started = performance.now();
    const controller = new AbortController();
    const releaseStream = abortOnPageHide(controller);

    try {
      const form = new FormData();
      for (const item of files) {
        form.append("files", item.file, item.file.name);
        form.append("document_types", item.documentType);
        form.append("chunk_sizes", String(item.chunkSize));
      }
      const response = await fetch(withBasePath("/api/train"), {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      const contentType = response.headers.get("content-type") || "";
      if (!response.ok || !contentType.includes("ndjson")) {
        const payload = await response.json().catch(() => ({}));
        const message = trainStartErrorMessage(response.status, payload, "Training");
        embeddingProgressStore.reset();
        setTrainError(message);
        setProgressMessage(message);
        append("error", "train", message);
        return;
      }
      if (!response.body) {
        throw new Error("Training stream was empty.");
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      let hadError = false;
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          const event = parseTrainStreamLine(line);
          if (!event || isHeartbeatEvent(event)) {
            continue;
          }
          if (isEmbeddingProgressEvent(event)) {
            embeddingProgressStore.update(
              event.completed,
              event.total,
              event.filename,
              event.estimated,
            );
            if (typeof event.percent === "number") {
              const nextPct = event.percent;
              setProgress((prev) => (prev === nextPct ? prev : nextPct));
            }
            continue;
          }
          if (typeof event.percent === "number") {
            const nextPct = event.percent;
            setProgress((prev) => (prev === nextPct ? prev : nextPct));
          }
          const duplicates = parseDuplicateReport(event.duplicates);
          if (duplicates) {
            setDuplicateReport(duplicates);
          }
          if (shouldLogTrainEvent(event) && event.message) {
            if (!isTrainStatsSummary(event)) {
              setProgressMessage(event.message);
            }
            append(event.level || "info", event.stage || "train", event.message);
          }
          if (event.type === "error") {
            embeddingProgressStore.reset();
            setTrainError(event.message || "Training failed.");
            finished = true;
            hadError = true;
          }
          if (event.type === "done" && event.corpus_id) {
            embeddingProgressStore.flush();
            finished = true;
            await fetch(withBasePath("/api/collection"), {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ corpusId: event.corpus_id }),
            });
            setTrainedCorpusId(event.corpus_id);
            setTrainedChunkCount(typeof event.chunk_count === "number" ? event.chunk_count : null);
            setLegacyEncoder(false);
            setCollectionDirty(false);
            setFiles((prev) => prev.map((item) => ({ ...item, trained: true })));
            append(
              "info",
              "train",
              `Collection ${event.corpus_id} trained in ${Math.round(performance.now() - started)} ms` +
                (event.chunk_count ? `, ${event.chunk_count} chunks` : "") +
                (typeof event.reconstruction_loss === "number"
                  ? `, reconstruction loss ${event.reconstruction_loss.toFixed(6)}`
                  : "") +
                ".",
            );
          }
        }
      }
      embeddingProgressStore.flush();
      if (!finished && !hadError) {
        append("warn", "train", "Training stream ended without a completion event.");
      }
    } catch (error) {
      embeddingProgressStore.reset();
      const message = error instanceof Error ? error.message : "Training request failed.";
      setTrainError(message);
      setProgressMessage(message);
      append("error", "train", message);
    } finally {
      releaseStream();
      await refreshPageUsage();
      setTraining(false);
    }
  }

  async function onIncrementalTrain() {
    if (training || clearing) {
      return;
    }
    setConfirmClear(false);
    setTrainError("");
    if (!trainedCorpusId) {
      setTrainError("Train the collection before adding documents.");
      append("error", "train", "Incremental train clicked before a collection was trained.");
      return;
    }
    if (pendingFiles.length === 0) {
      setTrainError("Upload at least one new document before incremental training.");
      append("error", "train", "Incremental train clicked with no new documents.");
      return;
    }
    if (overLimit) {
      setTrainError(overAllowanceMessage(allowance.used, allowance.staged));
      append(
        "error",
        "train",
        `Incremental train blocked: ${allowance.total} pages exceeds ${PAGE_LIMIT}.`,
      );
      return;
    }

    setTraining(true);
    setProgress(2);
    setProgressMessage("Starting incremental training…");
    embeddingProgressStore.reset();
    setDuplicateReport(null);
    append(
      "info",
      "train",
      `Incremental train started for collection ${trainedCorpusId}: ${pendingFiles.length} new file(s), ${pageTotal} pages in the combined collection.`,
    );
    const started = performance.now();
    const controller = new AbortController();
    const releaseStream = abortOnPageHide(controller);

    try {
      const form = new FormData();
      form.append("corpusId", String(trainedCorpusId));
      for (const item of pendingFiles) {
        form.append("files", item.file, item.file.name);
        form.append("document_types", item.documentType);
        form.append("chunk_sizes", String(item.chunkSize));
      }
      const response = await fetch(withBasePath("/api/train/increment"), {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      const contentType = response.headers.get("content-type") || "";
      if (!response.ok || !contentType.includes("ndjson")) {
        const payload = await response.json().catch(() => ({}));
        const message = trainStartErrorMessage(
          response.status,
          payload,
          "Incremental training",
        );
        embeddingProgressStore.reset();
        setTrainError(message);
        setProgressMessage(message);
        append("error", "train", message);
        return;
      }
      if (!response.body) {
        throw new Error("Incremental training stream was empty.");
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      let hadError = false;
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          const event = parseTrainStreamLine(line);
          if (!event || isHeartbeatEvent(event)) {
            continue;
          }
          if (isEmbeddingProgressEvent(event)) {
            embeddingProgressStore.update(
              event.completed,
              event.total,
              event.filename,
              event.estimated,
            );
            if (typeof event.percent === "number") {
              const nextPct = event.percent;
              setProgress((prev) => (prev === nextPct ? prev : nextPct));
            }
            continue;
          }
          if (typeof event.percent === "number") {
            const nextPct = event.percent;
            setProgress((prev) => (prev === nextPct ? prev : nextPct));
          }
          const duplicates = parseDuplicateReport(event.duplicates);
          if (duplicates) {
            setDuplicateReport(duplicates);
          }
          if (shouldLogTrainEvent(event) && event.message) {
            if (!isTrainStatsSummary(event)) {
              setProgressMessage(event.message);
            }
            append(event.level || "info", event.stage || "train", event.message);
          }
          if (event.type === "error") {
            embeddingProgressStore.reset();
            setTrainError(event.message || "Incremental training failed.");
            finished = true;
            hadError = true;
          }
          if (event.type === "done" && event.corpus_id) {
            embeddingProgressStore.flush();
            finished = true;
            await fetch(withBasePath("/api/collection"), {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ corpusId: event.corpus_id }),
            });
            setTrainedCorpusId(event.corpus_id);
            setTrainedChunkCount(typeof event.chunk_count === "number" ? event.chunk_count : null);
            setLegacyEncoder(false);
            setCollectionDirty(false);
            setFiles((prev) => prev.map((item) => ({ ...item, trained: true })));
            append(
              "info",
              "train",
              `Collection ${event.corpus_id} updated incrementally in ${Math.round(performance.now() - started)} ms` +
                (event.document_count ? `, ${event.document_count} documents` : "") +
                (event.chunk_count ? `, ${event.chunk_count} chunks` : "") +
                (typeof event.reconstruction_loss === "number"
                  ? `, reconstruction loss ${event.reconstruction_loss.toFixed(6)}`
                  : "") +
                ".",
            );
          }
        }
      }
      embeddingProgressStore.flush();
      if (!finished && !hadError) {
        append("warn", "train", "Incremental training stream ended without a completion event.");
      }
    } catch (error) {
      embeddingProgressStore.reset();
      const message = error instanceof Error ? error.message : "Incremental training request failed.";
      setTrainError(message);
      setProgressMessage(message);
      append("error", "train", message);
    } finally {
      releaseStream();
      await refreshPageUsage();
      setTraining(false);
    }
  }

  async function onClearCorpus() {
    if (!ownedCorpusId || clearing || training) {
      return;
    }
    setClearing(true);
    setClearError("");
    try {
      const response = await fetch(withBasePath("/api/corpus"), {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ corpusId: ownedCorpusId }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok && response.status !== 404) {
        const message = payload.error || `Clearing the corpus failed with HTTP ${response.status}.`;
        setClearError(message);
        append("error", "corpus", message);
        return;
      }
      const usage = toPageUsage(payload.usage);
      usageRequest.current += 1;
      if (usage) {
        setPageUsage(usage);
      } else {
        setPageUsage((prev) => ({ ...prev, corpusIds: [] }));
        await refreshPageUsage();
      }
      setFiles((prev) => prev.filter((item) => !item.trained && !item.restored));
      setTrainedCorpusId(null);
      setTrainedChunkCount(null);
      setLegacyEncoder(false);
      setCollectionDirty(false);
      setDuplicateReport(null);
      setTrainError("");
      setFileError("");
      setProgress(0);
      setProgressMessage("Corpus cleared. Add documents to start a new one.");
      embeddingProgressStore.reset();
      setConfirmClear(false);
      if (answeredSourceLabel && !answeredSourceLabel.startsWith("Britannica")) {
        setAnswer("");
        setAnswerIsMarkdown(false);
        setHits([]);
        setAnsweredSourceLabel(null);
        setAnsweredModel(null);
        setHitEmbeddingDim(null);
      }
      setAskError("");
      append(
        "info",
        "corpus",
        `Cleared corpus ${ownedCorpusId}.` +
          (usage ? ` ${usage.remaining} of ${usage.limit} pages remain.` : ""),
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : "Clearing the corpus failed.";
      setClearError(message);
      append("error", "corpus", message);
    } finally {
      setClearing(false);
    }
  }

  async function onAsk(event: FormEvent) {
    event.preventDefault();
    setAskError("");
    if (!question.trim() || asking) {
      return;
    }
    if (!canAskNow) {
      setAskError(
        pendingFiles.length > 0
          ? "Train incrementally after adding documents before asking a question, or switch to The Encyclopedia Britannica (1911)."
          : "Train the current file list before asking a question, or switch to The Encyclopedia Britannica (1911).",
      );
      append("error", "ask", "Question blocked because the user collection is not trained.");
      return;
    }
    if (!canAskQuestion(quota.used, quota.limit)) {
      setAskError(`Daily limit reached: ${quota.limit} questions per day.`);
      append("error", "quota", "Question blocked by the daily limit.");
      return;
    }

    const activeSource = corpusSource;
    const targetCorpusId =
      activeSource === "britannica" ? BRITANNICA_CORPUS_ID : trainedCorpusId;
    const targetLabel =
      activeSource === "britannica"
        ? `${BRITANNICA_CORPUS_LABEL} (corpus #${BRITANNICA_CORPUS_ID})`
        : `collection ${trainedCorpusId}`;

    askStartedAt.current = Date.now();
    setAskElapsedSeconds(0);
    setAsking(true);
    setAnswer("");
    setHits([]);
    setAnsweredSourceLabel(null);
    setAnsweredModel(null);
    append("info", "ask", `Question submitted against ${targetLabel}.`);
    const started = performance.now();
    try {
      const response = await fetch(withBasePath("/api/ask"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          corpusSource: activeSource,
          corpusId: targetCorpusId,
        }),
      });
      const payload = await response.json();
      if (payload.quota) {
        setQuota(payload.quota);
        writeStoredQuota(payload.quota);
        append(
          "info",
          "quota",
          `${payload.quota.used} of ${payload.quota.limit} questions used today.`,
        );
      }
      if (!response.ok) {
        const message = payload.error || "The question could not be processed.";
        setAskError(message);
        append("error", "ask", message);
        return;
      }
      setAnswer(payload.answer || "");
      // Passage fallbacks stay plain text so raw chunks are not reformatted.
      setAnswerIsMarkdown(Boolean(payload.retrieval?.rewriteUsed && payload.hits?.length));
      setHits(payload.hits || []);
      setAnsweredSourceLabel(
        activeSource === "britannica"
          ? `Britannica 1911 · corpus #${BRITANNICA_CORPUS_ID}`
          : payload.corpusLabel || `Collection ${trainedCorpusId}`,
      );
      const retrieval = payload.retrieval || {};
      const usedClaude = retrieval.rewriteProvider === "claude";
      setAnsweredModel(
        retrieval.rewriteUsed && retrieval.rewriteModel ? String(retrieval.rewriteModel) : null,
      );
      const retrievedDim =
        typeof retrieval.embeddingDim === "number" && retrieval.embeddingDim > 0
          ? retrieval.embeddingDim
          : activeEmbedDim;
      setHitEmbeddingDim(retrievedDim);
      if (retrieval.fallbackReason) {
        append("warn", "retrieve", String(retrieval.fallbackReason));
      }
      const retrievalPath = retrieval.retrievalPath || "256d->full";
      const stageSummary = formatRetrievalStages({ ...retrieval, retrievalPath });
      append(
        "info",
        "retrieve",
        `Retrieval [${targetLabel}] (${retrievalPath}) — ${stageSummary}, kept ${retrieval.kept ?? "?"}, provider=${retrieval.embeddingProvider || (retrieval.stubEmbeddings ? "stub" : "qwen")} (${retrievedDim}-d), stub=${Boolean(retrieval.stubEmbeddings)} in ${Math.round(performance.now() - started)} ms.`,
      );
      for (const entry of retrievalStatsLogs(retrieval.stats)) {
        append(entry.level, "retrieve", entry.message);
      }
      for (const hit of payload.hits || []) {
        const coarsePart =
          typeof hit.similarity_32 === "number"
            ? `32-d ${Number(hit.similarity_32).toFixed(3)} · `
            : "";
        append(
          "info",
          "retrieve",
          `chunk ${hit.chunk_id}: ${coarsePart}256-d ${Number(hit.similarity_256).toFixed(3)} · ${retrievedDim}-d ${Number(hit.similarity_1500).toFixed(3)}.`,
        );
      }
      append(
        "info",
        "ask",
        retrieval.rewriteUsed
          ? usedClaude
            ? `Answer written with Claude model ${retrieval.rewriteModel}.`
            : `Answer rewritten with local chat model ${retrieval.rewriteModel || "qwen3:14b"}.`
          : retrieval.rewriteFallback
            ? `${usedClaude ? "Claude answer" : "Local Qwen rewrite"} was unavailable (${retrieval.rewriteFallback}). Showing retrieved passages.`
            : "Answer ready from re-ranked passages.",
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : "request failed";
      setAskError("The question could not be processed.");
      append("error", "ask", message);
    } finally {
      setAsking(false);
    }
  }

  const voyageActive = Boolean(
    health?.python.reachable && health.python.embeddingProvider === "voyage",
  );
  const activeEmbedDim = health?.python.reachable ? health.python.embeddingDim : 1500;
  const displayedHitDim = hitEmbeddingDim ?? activeEmbedDim;
  const voyageProjectLabel = [
    health?.python.voyage.projectName,
    health?.python.voyage.projectId ? `(${health.python.voyage.projectId})` : null,
  ]
    .filter(Boolean)
    .join(" ");
  const claudeHealth = health?.python.claude;
  const claudeActive = Boolean(health?.python.reachable && claudeHealth?.configured);
  const qwenStatusText = health
    ? voyageActive
      ? health.python.qwenReachable
        ? "chat ok"
        : "passages only"
      : health.python.qwenReachable
        ? "reachable"
        : "stub fallback"
    : "checking…";

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="site-header-inner">
          <div className="brand-block">
            <h1>CorpusFit</h1>
            <p className="brand-tagline">
              Collection-specific document QA · PCA-256 search + {activeEmbedDim}-d ranking
            </p>
          </div>
          <section className="status-bar" aria-label="Service status">
            <span
              className="status-pill"
              title={
                health
                  ? health.python.reachable
                    ? "Python service is reachable"
                    : `Python service not reachable (${health.python.detail})`
                  : "Checking Python service"
              }
            >
              <span
                className={`status-dot ${
                  health ? (health.python.reachable ? "ok" : "error") : "pending"
                }`}
                aria-hidden="true"
              />
              <strong>Python</strong>
              <span>
                {health ? (health.python.reachable ? "ok" : "offline") : "…"}
              </span>
            </span>

            {voyageActive && health ? (
              <span
                className="status-pill"
                title={
                  `Voyage AI embeddings: ${health.python.embeddingModel} (${health.python.embeddingDim}-d)` +
                  (voyageProjectLabel ? ` · project ${voyageProjectLabel}` : "")
                }
              >
                <span className="status-dot ok" aria-hidden="true" />
                <strong>Voyage</strong>
                <span>
                  {health.python.embeddingModel} · {health.python.embeddingDim}d
                </span>
              </span>
            ) : null}

            {claudeActive && claudeHealth ? (
              <span
                className="status-pill"
                title={`Claude answers configured · ${claudeHealth.model}`}
              >
                <span className="status-dot ok" aria-hidden="true" />
                <strong>Claude</strong>
                <span>{claudeHealth.model}</span>
              </span>
            ) : null}

            {voyageActive && claudeActive ? null : (
              <span
                className="status-pill"
                title={
                  health
                    ? voyageActive
                      ? health.python.qwenReachable
                        ? `Local Qwen chat is reachable (${health.python.qwenChatModel || "qwen3:14b"})`
                        : "Local Qwen chat not reachable · Voyage retrieval stays active, answers show retrieved passages"
                      : health.python.qwenReachable
                        ? "Local Qwen is reachable"
                        : "Local Qwen not reachable · stub embeddings"
                    : "Checking local Qwen"
                }
              >
                <span
                  className={`status-dot ${
                    health ? (health.python.qwenReachable ? "ok" : "warn") : "pending"
                  }`}
                  aria-hidden="true"
                />
                <strong>Qwen</strong>
                <span>{qwenStatusText}</span>
              </span>
            )}

            <span
              className="status-pill"
              title={
                health
                  ? health.database.reachable
                    ? "MariaDB is reachable"
                    : `MariaDB not reachable (${health.database.detail})`
                  : "Checking MariaDB"
              }
            >
              <span
                className={`status-dot ${
                  health ? (health.database.reachable ? "ok" : "error") : "pending"
                }`}
                aria-hidden="true"
              />
              <strong>MariaDB</strong>
              <span>
                {health ? (health.database.reachable ? "ok" : "offline") : "…"}
              </span>
            </span>

            <span
              className="status-pill quota-pill"
              title={`${quota.used} of ${quota.limit} questions used today (${questionsLeft} remaining)`}
            >
              <strong>Quota</strong>
              <span>
                {quota.used}/{quota.limit}
              </span>
            </span>
          </section>
        </div>
      </header>

      <div className="main-scroll">
        <main>
          <p className="mobile-lede">
            Upload a private document set, fit a collection-specific PCA-256 projection, then ask
            questions against those pages. Small collections search the original {activeEmbedDim}-d
            embeddings directly; collections over 10,000 chunks take the top 200 PCA-256 matches
            and re-rank them with those embeddings.
          </p>

          <div className="workspace">
            <div className="workspace-col workspace-col-left">
              <section className="panel upload-panel" aria-labelledby="upload-heading">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <span className="step-tag">01</span>
                    <h2 id="upload-heading">Upload documents</h2>
                  </div>
                  <span
                    className={`pill-badge${overLimit || allowance.remaining === 0 ? " over" : ""}`}
                    data-pages-remaining={allowance.remaining}
                    title={`${allowance.used} pages used. Usage is shared across tabs and windows on this network and resets after ${pageUsage.ttlDays} days without activity.`}
                  >
                    {allowance.remaining} of {PAGE_LIMIT} pages remaining
                  </span>
                </div>
                <p className="hint">
                  PDF, Word (.docx), Markdown, text, .tab, or webpage URL · {PAGE_LIMIT}-page
                  allowance. Pages you train stay used even if you clear your corpus.
                </p>
                <div
                  className={`dropzone${dragOver ? " dragover" : ""}`}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={onDrop}
                >
                  <p>Drag files here, or choose them from disk.</p>
                  <input
                    ref={fileInputRef}
                    id="file-input"
                    type="file"
                    multiple
                    accept={FILE_INPUT_ACCEPT}
                    onChange={(event) => {
                      if (event.target.files) {
                        void addFiles(event.target.files);
                        event.target.value = "";
                      }
                    }}
                  />
                  <label className="file-button" htmlFor="file-input">
                    Choose files
                  </label>
                </div>

                <form className="url-crawl-form" onSubmit={onCrawl}>
                  <div className="url-crawl-row">
                    <label htmlFor="crawl-url" className="sr-only">
                      Webpage URL to fetch or crawl
                    </label>
                    <input
                      id="crawl-url"
                      type="url"
                      value={crawlUrl}
                      onChange={(event) => setCrawlUrl(event.target.value)}
                      placeholder="https://example.com/docs"
                      disabled={crawling || training}
                      autoComplete="off"
                      spellCheck={false}
                    />
                    <button
                      type="submit"
                      className="secondary url-crawl-submit"
                      disabled={crawling || training || !crawlUrl.trim()}
                    >
                      {crawling
                        ? "Crawling…"
                        : crawlSameDomain
                          ? "Crawl"
                          : "Fetch URL"}
                    </button>
                  </div>
                  <div className="url-crawl-options">
                    <label className="crawl-toggle">
                      <input
                        type="checkbox"
                        checked={crawlSameDomain}
                        onChange={(event) => setCrawlSameDomain(event.target.checked)}
                        disabled={crawling || training}
                      />
                      <span>Crawl same-domain links</span>
                    </label>
                    {crawlSameDomain ? (
                      <label className="crawl-limit">
                        <span>Max text pages</span>
                        <input
                          type="number"
                          min={1}
                          max={CRAWL_PAGE_LIMIT}
                          value={crawlMaxPages}
                          onChange={(event) => {
                            const val = Number(event.target.value);
                            if (Number.isFinite(val)) {
                              setCrawlMaxPages(
                                Math.max(1, Math.min(CRAWL_PAGE_LIMIT, Math.trunc(val))),
                              );
                            }
                          }}
                          disabled={crawling || training}
                          aria-label="Maximum text pages to crawl"
                          title={`Up to ${CRAWL_PAGE_LIMIT} pages of text per crawl, estimated at 3,000 characters per page.`}
                        />
                      </label>
                    ) : null}
                  </div>
                </form>

                {fileError ? (
                  <p className="banner error" role="alert">
                    {fileError}
                  </p>
                ) : null}

                <div className="file-list-wrap">
                  {files.length === 0 ? (
                    <p className="empty">No documents uploaded yet.</p>
                  ) : (
                    <ul className="file-list">
                      {files.map((item) => (
                        <li key={item.id}>
                          <div className="file-row-top">
                            <div className="file-meta">
                              <strong title={item.sourceUrl || item.file.name}>
                                {item.file.name}
                              </strong>
                              <span>
                                {item.pages} page{item.pages === 1 ? "" : "s"} ·{" "}
                                {item.method === "pdf-pages" ? "counted" : "estimated"}
                                {item.restored
                                  ? " · restored"
                                  : ` · ${(item.file.size / 1024).toFixed(1)} KB`}
                                {item.sourceUrl ? " · web" : ""}
                                {item.trained ? " · trained" : trainedCorpusId ? " · new" : ""}
                              </span>
                            </div>
                            {item.trained ? (
                              <span className="file-status-tag">In collection</span>
                            ) : (
                              <button
                                type="button"
                                className="secondary compact"
                                onClick={() => removeFile(item.id)}
                                aria-label={`Remove ${item.file.name}`}
                              >
                                Remove
                              </button>
                            )}
                          </div>
                          <div
                            className="doc-type-row"
                            role="radiogroup"
                            aria-label={`Document type for ${item.file.name}`}
                          >
                            <div className="doc-type-options">
                              {DOCUMENT_TYPE_OPTIONS.map((option) => {
                                const preset = DOCUMENT_TYPE_PRESETS[option];
                                const selected = item.documentType === option;
                                return (
                                  <label
                                    key={option}
                                    className={`doc-type-option${selected ? " is-selected" : ""}${
                                      item.trained || training ? " is-locked" : ""
                                    }`}
                                  >
                                    <input
                                      type="radio"
                                      name={`doc-type-${item.id}`}
                                      value={option}
                                      checked={selected}
                                      disabled={item.trained || training}
                                      onChange={() => setDocumentType(item.id, option)}
                                    />
                                    <span>{preset.label}</span>
                                  </label>
                                );
                              })}
                            </div>
                            <span className="doc-type-meta">
                              {chunkWindowSummary(item.documentType, item.chunkSize)}
                            </span>
                          </div>
                          <div
                            className="doc-type-row chunk-size-row"
                            role="radiogroup"
                            aria-label={`Chunk size for ${item.file.name}`}
                            aria-describedby={pendingFiles.length > 0 ? "chunk-size-note" : undefined}
                          >
                            <span className="chunk-size-label">Chunk size</span>
                            <div className="doc-type-options">
                              {CHUNK_SIZE_OPTIONS.map((size) => {
                                const selected = item.chunkSize === size;
                                return (
                                  <label
                                    key={size}
                                    className={`doc-type-option${selected ? " is-selected" : ""}${
                                      item.trained || training ? " is-locked" : ""
                                    }`}
                                  >
                                    <input
                                      type="radio"
                                      name={`chunk-size-${item.id}`}
                                      value={size}
                                      checked={selected}
                                      disabled={item.trained || training}
                                      onChange={() => setChunkSize(item.id, size)}
                                    />
                                    <span>{size} tokens</span>
                                  </label>
                                );
                              })}
                            </div>
                          </div>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
                {pendingFiles.length > 0 ? (
                  <p id="chunk-size-note" className="hint chunk-size-note">
                    {CHUNK_SIZE_NOTE}
                  </p>
                ) : null}

                <div className={`meter${overLimit ? " over" : ""}`}>
                  <div className="meter-label">
                    <span>
                      {allowance.total} / {PAGE_LIMIT} pages · {allowance.used} used
                      {allowance.staged > 0 ? ` · ${allowance.staged} new` : ""}
                    </span>
                    <span>{overLimit ? "Over limit" : "Within limit"}</span>
                  </div>
                  <div className="meter-track" aria-hidden="true">
                    <div
                      className="meter-fill"
                      style={{ width: `${Math.min(100, (allowance.total / PAGE_LIMIT) * 100)}%` }}
                    />
                  </div>
                </div>
                {ownedCorpusId ? (
                  <div className="clear-corpus" data-clear-corpus="">
                    {confirmClear ? (
                      <div
                        className="clear-corpus-confirm"
                        role="alertdialog"
                        aria-labelledby="clear-corpus-title"
                        aria-describedby="clear-corpus-desc"
                      >
                        <strong id="clear-corpus-title">Clear your corpus?</strong>
                        <p id="clear-corpus-desc">
                          This permanently deletes your documents, their embeddings, and the
                          collection&apos;s projection. Used pages are not refunded: you will still
                          have {allowance.remaining} of {PAGE_LIMIT} pages remaining.
                        </p>
                        <div className="row">
                          <button
                            type="button"
                            className="danger compact"
                            onClick={() => void onClearCorpus()}
                            disabled={clearing || training || crawling || asking}
                          >
                            {clearing ? "Clearing…" : "Yes, clear corpus"}
                          </button>
                          <button
                            type="button"
                            className="secondary compact"
                            onClick={() => {
                              setConfirmClear(false);
                              setClearError("");
                            }}
                            disabled={clearing}
                            autoFocus
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="row">
                        <button
                          type="button"
                          className="secondary compact"
                          onClick={() => {
                            setClearError("");
                            setConfirmClear(true);
                          }}
                          disabled={training || crawling || asking}
                        >
                          Clear my corpus
                        </button>
                        <span className="hint inline-status">
                          {training
                            ? "You can clear your corpus after training finishes."
                            : "Remove your documents and start a new corpus."}
                        </span>
                      </div>
                    )}
                    {clearError ? (
                      <p className="banner error" role="alert">
                        {clearError}
                      </p>
                    ) : null}
                  </div>
                ) : null}
              </section>

              <section className="panel train-panel" aria-labelledby="train-heading">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <span className="step-tag">02</span>
                    <h2 id="train-heading">Train the collection</h2>
                  </div>
                  {trainedCorpusId && pendingFiles.length === 0 ? (
                    <span className="pill-badge ready-badge">
                      Collection {trainedCorpusId} ready
                    </span>
                  ) : null}
                </div>
                <p className="hint">
                  Fits a collection PCA-256 projection and writes 256-d vectors. Add files later to
                  train incrementally and refit the projection.
                </p>
                <div
                  className={`chunk-notice${chunkNotice.exceeds ? " exceeds" : ""}`}
                  data-chunk-notice={chunkNotice.kind}
                >
                  <p>{pcaThresholdExplanation(pcaThreshold)}</p>
                  <div role="status" aria-live="polite">
                    {chunkNotice.message ? (
                      <p className="chunk-notice-status">
                        {chunkNotice.exceeds ? <strong>Threshold exceeded. </strong> : null}
                        {chunkNotice.message}
                      </p>
                    ) : null}
                  </div>
                </div>
                <div className="row">
                  <button
                    type="button"
                    onClick={() => void onTrain()}
                    disabled={
                      training ||
                      clearing ||
                      files.length === 0 ||
                      overLimit ||
                      Boolean(trainedCorpusId)
                    }
                  >
                    {training && !trainedCorpusId ? "Training…" : "Train collection"}
                  </button>
                  {trainedCorpusId ? (
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => void onIncrementalTrain()}
                      disabled={training || clearing || pendingFiles.length === 0 || overLimit}
                    >
                      {training ? "Training…" : "Train incrementally"}
                    </button>
                  ) : null}
                  {trainedCorpusId && pendingFiles.length === 0 ? (
                    <p className="ready">
                      Collection {trainedCorpusId} is trained and ready for questions.
                    </p>
                  ) : trainedCorpusId ? (
                    <p className="hint inline-status">
                      Collection {trainedCorpusId} stays trained; train incrementally to include new
                      files.
                    </p>
                  ) : (
                    <p className="hint inline-status">Train after adding documents.</p>
                  )}
                </div>
                <EmbeddingProgressBar store={embeddingProgressStore} />
                {duplicateReport && duplicateReport.removedChunks > 0 && !trainError ? (
                  <p className="banner duplicate-report" role="status" data-duplicate-report="">
                    {formatDuplicateReport(duplicateReport)}
                  </p>
                ) : null}
                <div className="progress-block" aria-live="polite">
                  <div className="meter-label">
                    <span>Training progress</span>
                    <span>{progress}%</span>
                  </div>
                  <div className="meter-track">
                    <div className="meter-fill train" style={{ width: `${progress}%` }} />
                  </div>
                  <p className="progress-message">{progressMessage}</p>
                </div>
                {trainError ? (
                  <p className="banner error" role="alert">
                    {trainError}
                  </p>
                ) : null}
              </section>
            </div>

            <div className="workspace-col workspace-col-right">
              <section className="panel ask-panel" aria-labelledby="ask-heading">
                <div className="panel-header">
                  <div className="panel-title-group">
                    <span className="step-tag">03</span>
                    <h2 id="ask-heading">Ask a question</h2>
                  </div>
                  <span className="panel-meta">
                    {questionsLeft} of {QUESTION_DAILY_LIMIT} left ·{" "}
                    {claudeActive
                      ? "Claude answer"
                      : health && !health.python.qwenReachable
                        ? voyageActive
                          ? "passages only"
                          : "stub passages"
                        : "Qwen rewrite"}
                  </span>
                </div>
                <div
                  className="query-source-bar"
                  role="radiogroup"
                  aria-label="Question source"
                >
                  <span className="query-source-label">Source</span>
                  <div className="query-source-options">
                    <label
                      className={`query-source-option${
                        corpusSource === "user" ? " is-selected" : ""
                      }`}
                    >
                      <input
                        type="radio"
                        name="query-source"
                        value="user"
                        checked={corpusSource === "user"}
                        disabled={asking}
                        onChange={() => selectCorpusSource("user")}
                      />
                      <span>My documents</span>
                      {trainedCorpusId ? (
                        <span className="query-source-tag">#{trainedCorpusId}</span>
                      ) : null}
                    </label>
                    <label
                      className={`query-source-option${
                        corpusSource === "britannica" ? " is-selected" : ""
                      }`}
                    >
                      <input
                        type="radio"
                        name="query-source"
                        value="britannica"
                        checked={corpusSource === "britannica"}
                        disabled={asking}
                        onChange={() => selectCorpusSource("britannica")}
                      />
                      <span>{BRITANNICA_CORPUS_LABEL}</span>
                      <span className="query-source-tag">corpus #{BRITANNICA_CORPUS_ID}</span>
                    </label>
                  </div>
                </div>
                {isBritannica ? (
                  <p className="hint query-source-hint">
                    Querying {BRITANNICA_CORPUS_LABEL} (read-only corpus #{BRITANNICA_CORPUS_ID}) —
                    ready immediately without uploading or training documents.
                  </p>
                ) : null}
                {claudeActive && health && !health.python.qwenReachable && !voyageActive ? (
                  <p className="hint">
                    Local Qwen is down; retrieval uses stub embeddings and Claude writes the
                    answer.
                  </p>
                ) : null}
                {health && !claudeActive && !health.python.qwenReachable ? (
                  <p className="hint">
                    {voyageActive
                      ? `Local Qwen chat is down; retrieval uses Voyage (${health.python.embeddingModel}) embeddings and falls back to retrieved passages.`
                      : "Local Qwen is down; retrieval uses stub embeddings and falls back to retrieved passages."}
                  </p>
                ) : null}
                <form className="ask-form" onSubmit={onAsk}>
                  <label htmlFor="question" className="sr-only">
                    Question
                  </label>
                  <div className="ask-form-row">
                    <textarea
                      id="question"
                      rows={2}
                      value={question}
                      onChange={(event) => setQuestion(event.target.value)}
                      placeholder={
                        isBritannica
                          ? `Ask about an entry, fact, or topic in ${BRITANNICA_CORPUS_LABEL}…`
                          : "Ask about a fact, definition, or passage in the trained documents…"
                      }
                      disabled={!canAskQuestion(quota.used, quota.limit)}
                    />
                    <button
                      type="submit"
                      className="ask-submit"
                      disabled={
                        asking ||
                        !question.trim() ||
                        !canAskNow ||
                        !canAskQuestion(quota.used, quota.limit)
                      }
                    >
                      {asking ? "Searching…" : "Ask"}
                    </button>
                  </div>
                </form>
                {asking ? <AskElapsedTimer seconds={askElapsedSeconds} /> : null}
                {!canAskQuestion(quota.used, quota.limit) ? (
                  <p className="banner warn" role="status">
                    You have used all {QUESTION_DAILY_LIMIT} questions for today.
                  </p>
                ) : null}
                {askError ? (
                  <p className="banner error" role="alert">
                    {askError}
                  </p>
                ) : null}
              </section>

              <section className="panel answer-panel" aria-labelledby="answer-heading">
                <div className="answer-header">
                  <h2 id="answer-heading">Answer</h2>
                  <div className="answer-badges">
                    {answeredSourceLabel ? (
                      <span className="pill-badge ready-badge">{answeredSourceLabel}</span>
                    ) : isBritannica ? (
                      <span className="pill-badge">
                        Britannica 1911 · corpus #{BRITANNICA_CORPUS_ID}
                      </span>
                    ) : null}
                    {answer && answeredModel ? (
                      <span
                        className="pill-badge answer-model-badge"
                        title={`Answered by ${claudeModelLabel(answeredModel)}`}
                      >
                        Answered by {answeredModel}
                      </span>
                    ) : null}
                    {answer && hits.length > 0 ? (
                      <span className="pill-badge">
                        {hits.length} cited {hits.length === 1 ? "passage" : "passages"}
                      </span>
                    ) : null}
                  </div>
                </div>
                {answer ? (
                  <div
                    className="answer-scroll"
                    tabIndex={0}
                    aria-label="Answer and cited passages"
                  >
                    {answerIsMarkdown ? (
                      <AnswerMarkdown source={answer} />
                    ) : (
                      <p className="answer">{answer}</p>
                    )}
                    {hits.length > 0 ? (
                      <div className="hits-section">
                        <p className="hits-heading">Retrieved passages</p>
                        <ol className="hits">
                          {hits.map((hit, idx) => (
                            <li key={hit.chunk_id}>
                              <div className="hit-scores">
                                <span>#{idx + 1}</span>
                                <span>
                                  {displayedHitDim}-d {hit.similarity_1500.toFixed(3)}
                                </span>
                                <span>256-d {hit.similarity_256.toFixed(3)}</span>
                                {typeof hit.similarity_32 === "number" ? (
                                  <span>32-d {hit.similarity_32.toFixed(3)}</span>
                                ) : null}
                              </div>
                              <p>{hit.body}</p>
                            </li>
                          ))}
                        </ol>
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="answer-empty">
                    <p className="empty">
                      {isBritannica
                        ? `Ask a question against ${BRITANNICA_CORPUS_LABEL} (corpus #${BRITANNICA_CORPUS_ID}) to see the rewritten answer and retrieved passages here.`
                        : "Ask a question after training to see the rewritten answer and retrieved passages here, or switch the source above to The Encyclopedia Britannica (1911)."}
                    </p>
                  </div>
                )}
              </section>
            </div>
          </div>

          <footer className="note">
            Britannica weights and third-party model credentials are not stored in this repository.
            Daily questions are counted per session cookie, not per named account.
          </footer>
        </main>
      </div>

      <div className="log-dock">
        <div className="log-dock-inner">
          <DeveloperLog
            entries={log}
            verbosity={verbosity}
            onVerbosityChange={(level) => {
              setVerbosity(level);
              append("debug", "log", `Verbosity set to ${level}.`);
            }}
            onClear={() => setLog([])}
          />
        </div>
      </div>
    </div>
  );
}
