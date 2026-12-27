"use client";

import { DragEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";
import DeveloperLog from "@/app/components/DeveloperLog";
import {
  PAGE_LIMIT,
  QUESTION_DAILY_LIMIT,
  canAskQuestion,
  countPdfPagesFromBytes,
  estimatePagesFromText,
  extensionOf,
  isAcceptedFilename,
  isOverPageLimit,
  remainingQuestions,
  totalPages,
  utcDateKey,
  type PageMethod,
} from "@/lib/limits";
import {
  chunkWindowSummary,
  type DocumentType,
  type DocumentTypeSelection,
} from "@/lib/document-types";
import type { LogEntry, LogLevel } from "@/lib/log";

type Health = {
  python: {
    reachable: boolean;
    detail: string;
    qwenReachable: boolean;
    database: { reachable: boolean; detail: string };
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
  documentType: DocumentTypeSelection;
};

type Quota = {
  date: string;
  used: number;
  limit: number;
  remaining: number;
};

type Hit = {
  chunk_id: number;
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

async function inspectLocally(file: File): Promise<PendingFile> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const ext = extensionOf(file.name);
  if (ext === ".pdf") {
    const pages = countPdfPagesFromBytes(bytes);
    if (pages) {
      return {
        id: `${file.name}-${file.size}-${file.lastModified}`,
        file,
        pages,
        method: "pdf-pages",
        detail: `${pages} PDF page${pages === 1 ? "" : "s"} counted in the browser.`,
        trained: false,
        documentType: null,
      };
    }
  }
  const text = ext === ".pdf" || ext === ".docx" ? "" : await file.text();
  const pages =
    ext === ".pdf" || ext === ".docx"
      ? Math.max(1, Math.ceil(file.size / 3000))
      : estimatePagesFromText(text);
  return {
    id: `${file.name}-${file.size}-${file.lastModified}`,
    file,
    pages,
    method: "character-estimate",
    detail:
      ext === ".pdf" || ext === ".docx"
        ? `Estimated ${pages} page${pages === 1 ? "" : "s"} from file size until the server recounts.`
        : `Estimated ${pages} page${pages === 1 ? "" : "s"} at 3,000 characters per page.`,
    trained: false,
    documentType: null,
  };
}

export default function HomePage() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const logId = useRef(0);
  const booted = useRef(false);
  const [files, setFiles] = useState<PendingFile[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState(0);
  const [progressMessage, setProgressMessage] = useState("No training run yet.");
  const [trainedCorpusId, setTrainedCorpusId] = useState<number | null>(null);
  const [collectionDirty, setCollectionDirty] = useState(false);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [answer, setAnswer] = useState("");
  const [hits, setHits] = useState<Hit[]>([]);
  const [askError, setAskError] = useState("");
  const [trainError, setTrainError] = useState("");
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

  const trainedFiles = useMemo(() => files.filter((item) => item.trained), [files]);
  const pendingFiles = useMemo(() => files.filter((item) => !item.trained), [files]);
  const pageTotal = useMemo(() => totalPages(files.map((item) => item.pages)), [files]);
  const overLimit = isOverPageLimit(pageTotal);
  const questionsLeft = remainingQuestions(quota.used, quota.limit);
  const canAskNow = Boolean(trainedCorpusId) && pendingFiles.length === 0 && !collectionDirty;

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
    fetch("/api/session", { method: "POST" })
      .then(() => append("debug", "session", "Session cookie is ready."))
      .catch(() => append("warn", "session", "Session request failed."));
    fetch("/api/health")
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
        append(
          data.python.qwenReachable ? "info" : "warn",
          "health",
          data.python.qwenReachable
            ? "Local Qwen is reachable."
            : "Local Qwen is not reachable; stub embeddings will be used if you train.",
        );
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
            qwenReachable: false,
            database: { reachable: false, detail: "health check failed" },
          },
          database: { reachable: false, detail: "health check failed" },
        });
        append("error", "health", "Health check failed.");
      });
    fetch("/api/quota")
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
        setFileError("Upload PDF, Word (.docx), Markdown, or plain text files.");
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
      const response = await fetch("/api/pages", { method: "POST", body: form });
      const payload = await response.json();
      const elapsed = Math.round(performance.now() - started);
      if (!response.ok) {
        append("warn", "pages", payload.error || "Server page count failed; using local estimates.");
      } else {
        const byName = new Map<string, { pages: number; method: PageMethod; detail: string }>();
        for (const row of payload.files || []) {
          byName.set(row.filename, row);
        }
        for (let i = 0; i < next.length; i += 1) {
          const server = byName.get(next[i].file.name);
          if (server) {
            next[i] = { ...next[i], pages: server.pages, method: server.method, detail: server.detail };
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

    const counted = totalPages(next.map((item) => item.pages));
    if (isOverPageLimit(counted)) {
      append(
        "error",
        "pages",
        trainedCorpusId
          ? `Rejected upload: ${counted} pages including already trained documents exceeds the ${PAGE_LIMIT}-page limit.`
          : `Rejected upload: ${counted} pages exceeds the ${PAGE_LIMIT}-page limit.`,
      );
      setFileError(
        trainedCorpusId
          ? `This collection would be ${counted} pages including documents already trained. Remove new files until the total is ${PAGE_LIMIT} or fewer.`
          : `This collection would be ${counted} pages. Remove files until the total is ${PAGE_LIMIT} or fewer.`,
      );
    }
    setFiles(next);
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
    setFileError("");
    if (trainedCorpusId) {
      setCollectionDirty(next.some((item) => !item.trained));
    }
    if (target) {
      append("info", "upload", `Removed ${target.file.name}.`);
    }
  }

  function setDocumentType(id: string, nextType: DocumentTypeSelection) {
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
      `Set ${target.file.name} type to ${nextType ?? "unspecified"} (${chunkWindowSummary(nextType)}).`,
    );
  }

  function onDocumentTypeClick(id: string, current: DocumentTypeSelection, clicked: DocumentType) {
    if (current === clicked) {
      setDocumentType(id, null);
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
    void addFiles(event.dataTransfer.files);
  }

  async function onTrain() {
    if (training) {
      return;
    }
    setTrainError("");
    if (files.length === 0) {
      setTrainError("Upload at least one document before training.");
      append("error", "train", "Train clicked with an empty file list.");
      return;
    }
    if (overLimit) {
      setTrainError(`This collection is ${pageTotal} pages. The limit is ${PAGE_LIMIT}.`);
      append("error", "train", `Train blocked: ${pageTotal} pages exceeds ${PAGE_LIMIT}.`);
      return;
    }

    setTraining(true);
    setProgress(2);
    setProgressMessage("Starting training…");
    append("info", "train", `Train started for ${files.length} file(s), ${pageTotal} pages.`);
    const started = performance.now();

    try {
      const form = new FormData();
      for (const item of files) {
        form.append("files", item.file, item.file.name);
        form.append("document_types", item.documentType ?? "");
      }
      const response = await fetch("/api/train", { method: "POST", body: form });
      const contentType = response.headers.get("content-type") || "";
      if (!response.ok || !contentType.includes("ndjson")) {
        const payload = await response.json().catch(() => ({}));
        const message = payload.error || `Training failed with HTTP ${response.status}.`;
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
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }
          const event = JSON.parse(line) as {
            type?: string;
            level?: LogLevel;
            stage?: string;
            message?: string;
            percent?: number;
            corpus_id?: number;
            elapsed_ms?: number;
            reconstruction_loss?: number;
            chunk_count?: number;
          };
          if (typeof event.percent === "number") {
            setProgress(event.percent);
          }
          if (event.message) {
            setProgressMessage(event.message);
            append(event.level || "info", event.stage || "train", event.message);
          }
          if (event.type === "error") {
            setTrainError(event.message || "Training failed.");
            finished = true;
          }
          if (event.type === "done" && event.corpus_id) {
            finished = true;
            setTrainedCorpusId(event.corpus_id);
            setCollectionDirty(false);
            setFiles((prev) => prev.map((item) => ({ ...item, trained: true })));
            await fetch("/api/collection", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ corpusId: event.corpus_id }),
            });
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
      if (!finished && !trainError) {
        append("warn", "train", "Training stream ended without a completion event.");
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Training request failed.";
      setTrainError(message);
      setProgressMessage(message);
      append("error", "train", message);
    } finally {
      setTraining(false);
    }
  }

  async function onIncrementalTrain() {
    if (training) {
      return;
    }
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
      setTrainError(
        `This collection is ${pageTotal} pages including documents already trained. The limit is ${PAGE_LIMIT}.`,
      );
      append(
        "error",
        "train",
        `Incremental train blocked: ${pageTotal} pages exceeds ${PAGE_LIMIT} for the combined collection.`,
      );
      return;
    }

    setTraining(true);
    setProgress(2);
    setProgressMessage("Starting incremental training…");
    append(
      "info",
      "train",
      `Incremental train started for collection ${trainedCorpusId}: ${pendingFiles.length} new file(s), ${pageTotal} pages in the combined collection.`,
    );
    const started = performance.now();

    try {
      const form = new FormData();
      form.append("corpusId", String(trainedCorpusId));
      for (const item of pendingFiles) {
        form.append("files", item.file, item.file.name);
        form.append("document_types", item.documentType ?? "");
      }
      const response = await fetch("/api/train/increment", { method: "POST", body: form });
      const contentType = response.headers.get("content-type") || "";
      if (!response.ok || !contentType.includes("ndjson")) {
        const payload = await response.json().catch(() => ({}));
        const message = payload.error || `Incremental training failed with HTTP ${response.status}.`;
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
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }
          const event = JSON.parse(line) as {
            type?: string;
            level?: LogLevel;
            stage?: string;
            message?: string;
            percent?: number;
            corpus_id?: number;
            elapsed_ms?: number;
            reconstruction_loss?: number;
            chunk_count?: number;
            document_count?: number;
          };
          if (typeof event.percent === "number") {
            setProgress(event.percent);
          }
          if (event.message) {
            setProgressMessage(event.message);
            append(event.level || "info", event.stage || "train", event.message);
          }
          if (event.type === "error") {
            setTrainError(event.message || "Incremental training failed.");
            finished = true;
          }
          if (event.type === "done" && event.corpus_id) {
            finished = true;
            setTrainedCorpusId(event.corpus_id);
            setCollectionDirty(false);
            setFiles((prev) => prev.map((item) => ({ ...item, trained: true })));
            await fetch("/api/collection", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ corpusId: event.corpus_id }),
            });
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
      if (!finished && !trainError) {
        append("warn", "train", "Incremental training stream ended without a completion event.");
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Incremental training request failed.";
      setTrainError(message);
      setProgressMessage(message);
      append("error", "train", message);
    } finally {
      setTraining(false);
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
          ? "Train incrementally after adding documents before asking a question."
          : "Train the current file list before asking a question.",
      );
      append("error", "ask", "Question blocked because the collection is not trained.");
      return;
    }
    if (!canAskQuestion(quota.used, quota.limit)) {
      setAskError(`Daily limit reached: ${quota.limit} questions per day.`);
      append("error", "quota", "Question blocked by the daily limit.");
      return;
    }

    setAsking(true);
    setAnswer("");
    setHits([]);
    append("info", "ask", `Question submitted against collection ${trainedCorpusId}.`);
    const started = performance.now();
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, corpusId: trainedCorpusId }),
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
      setHits(payload.hits || []);
      const retrieval = payload.retrieval || {};
      append(
        "info",
        "retrieve",
        `Nearest-neighbor 256-d filter: ${retrieval.candidates ?? "?"} of ${retrieval.corpusChunks ?? "?"} corpus chunks, kept ${retrieval.kept ?? "?"}, stub=${Boolean(retrieval.stubEmbeddings)} in ${Math.round(performance.now() - started)} ms.`,
      );
      for (const hit of payload.hits || []) {
        append(
          "info",
          "retrieve",
          `chunk ${hit.chunk_id}: nearest-neighbor 256-d ${Number(hit.similarity_256).toFixed(3)} · 1500-d ${Number(hit.similarity_1500).toFixed(3)}.`,
        );
      }
      append(
        "info",
        "ask",
        retrieval.rewriteUsed
          ? `Answer rewritten with local chat model ${retrieval.rewriteModel || "qwen3:14b"}.`
          : retrieval.rewriteFallback
            ? `Local Qwen rewrite was unavailable (${retrieval.rewriteFallback}). Showing retrieved passages.`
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

  return (
    <div className="app-shell">
      <div className="main-scroll">
        <main>
          <header className="hero">
        <p className="eyebrow">Document question answering</p>
        <h1>CorpusFit</h1>
        <p className="lede">
          Upload a private document set, train a collection-specific autoencoder, then ask
          questions against those pages. Retrieval searches a 256-dimensional manifold and
          re-ranks with the original 1500-dimensional embeddings.
        </p>
      </header>

      <section className="panel status-grid" aria-label="Service status">
        <p>
          <strong>Python</strong>
          <span>
            {health
              ? health.python.reachable
                ? "reachable"
                : `not reachable (${health.python.detail})`
              : "checking…"}
          </span>
        </p>
        <p>
          <strong>Qwen</strong>
          <span>
            {health
              ? health.python.qwenReachable
                ? "reachable"
                : "not reachable · stub embeddings"
              : "checking…"}
          </span>
        </p>
        <p>
          <strong>MariaDB</strong>
          <span>
            {health
              ? health.database.reachable
                ? "reachable"
                : `not reachable (${health.database.detail})`
              : "checking…"}
          </span>
        </p>
        <p>
          <strong>Questions today</strong>
          <span>
            {quota.used} / {quota.limit} used · {questionsLeft} remaining
          </span>
        </p>
      </section>

      <div className="workspace">
        <div className="workspace-col">
          <section className="panel" aria-labelledby="upload-heading">
            <h2 id="upload-heading">1. Upload documents</h2>
            <p className="hint">
              Limit: {PAGE_LIMIT} pages per collection, including documents already trained.
              PDF pages are counted from the file. Word, Markdown, and text files are estimated
              at 3,000 characters per page.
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
                accept=".pdf,.docx,.txt,.text,.md"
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

            {fileError ? (
              <p className="banner error" role="alert">
                {fileError}
              </p>
            ) : null}

            {files.length === 0 ? (
              <p className="empty">No documents uploaded yet.</p>
            ) : (
              <ul className="file-list">
                {files.map((item) => (
                  <li key={item.id}>
                    <div className="file-info">
                      <strong>{item.file.name}</strong>
                      <span>
                        {item.pages} page{item.pages === 1 ? "" : "s"} ·{" "}
                        {item.method === "pdf-pages" ? "counted" : "estimated"} ·{" "}
                        {(item.file.size / 1024).toFixed(1)} KB
                        {item.trained ? " · trained" : trainedCorpusId ? " · new" : ""}
                      </span>
                      <div
                        className="doc-type-row"
                        role="radiogroup"
                        aria-label={`Document type for ${item.file.name}`}
                      >
                        <label className="doc-type-option">
                          <input
                            type="radio"
                            name={`doc-type-${item.id}`}
                            value="fiction"
                            checked={item.documentType === "fiction"}
                            disabled={item.trained || training}
                            onChange={() => setDocumentType(item.id, "fiction")}
                            onClick={() =>
                              onDocumentTypeClick(item.id, item.documentType, "fiction")
                            }
                          />
                          <span>Fiction</span>
                        </label>
                        <label className="doc-type-option">
                          <input
                            type="radio"
                            name={`doc-type-${item.id}`}
                            value="nonfiction"
                            checked={item.documentType === "nonfiction"}
                            disabled={item.trained || training}
                            onChange={() => setDocumentType(item.id, "nonfiction")}
                            onClick={() =>
                              onDocumentTypeClick(item.id, item.documentType, "nonfiction")
                            }
                          />
                          <span>Nonfiction</span>
                        </label>
                        <span className="doc-type-meta">
                          {chunkWindowSummary(item.documentType)}
                        </span>
                        {item.documentType !== null && !item.trained ? (
                          <button
                            type="button"
                            className="doc-type-clear"
                            disabled={training}
                            onClick={() => setDocumentType(item.id, null)}
                            aria-label={`Clear document type for ${item.file.name}`}
                          >
                            Clear
                          </button>
                        ) : null}
                      </div>
                    </div>
                    {item.trained ? (
                      <span className="hint">In collection</span>
                    ) : (
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => removeFile(item.id)}
                        aria-label={`Remove ${item.file.name}`}
                      >
                        Remove
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}

            <div className={`meter${overLimit ? " over" : ""}`}>
              <div className="meter-label">
                <span>
                  {pageTotal} / {PAGE_LIMIT} pages
                  {trainedFiles.length > 0
                    ? ` · ${totalPages(trainedFiles.map((item) => item.pages))} already trained`
                    : ""}
                </span>
                <span>{overLimit ? "Over the limit" : "Within the limit"}</span>
              </div>
              <div className="meter-track" aria-hidden="true">
                <div
                  className="meter-fill"
                  style={{ width: `${Math.min(100, (pageTotal / PAGE_LIMIT) * 100)}%` }}
                />
              </div>
            </div>
          </section>

          <section className="panel" aria-labelledby="train-heading">
            <h2 id="train-heading">2. Train the collection</h2>
            <p className="hint">
              Training converts the files, embeds the chunks, fits a bottleneck autoencoder, and
              writes 256-d vectors. After a collection is trained, add more documents and train
              incrementally. That keeps the same collection, continues from the saved encoder,
              and re-projects every chunk if the encoder changes. Progress appears below while
              the run is in flight.
            </p>
            <div className="row">
              <button
                type="button"
                onClick={() => void onTrain()}
                disabled={training || files.length === 0 || overLimit || Boolean(trainedCorpusId)}
              >
                {training && !trainedCorpusId ? "Training…" : "Train collection"}
              </button>
              {trainedCorpusId ? (
                <button
                  type="button"
                  onClick={() => void onIncrementalTrain()}
                  disabled={training || pendingFiles.length === 0 || overLimit}
                >
                  {training ? "Training…" : "Train incrementally"}
                </button>
              ) : null}
              {trainedCorpusId && pendingFiles.length === 0 ? (
                <p className="ready">
                  Collection {trainedCorpusId} is trained and ready for questions. Add documents
                  to train incrementally.
                </p>
              ) : trainedCorpusId ? (
                <p className="hint">
                  Collection {trainedCorpusId} stays trained. Train incrementally to add the new
                  documents.
                </p>
              ) : (
                <p className="hint">Train after the first file list is ready.</p>
              )}
            </div>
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

        <div className="workspace-col">
          <section className="panel" aria-labelledby="ask-heading">
            <h2 id="ask-heading">3. Ask a question</h2>
            <p className="hint">
              {questionsLeft} of {QUESTION_DAILY_LIMIT} questions remaining today. The count
              resets at midnight UTC and is stored for this browser session.
              {health && !health.python.qwenReachable
                ? " Local Qwen is down, so retrieval uses stub embeddings, the answer falls back to retrieved passages, and matching usually needs close wording from the uploaded files."
                : " When local Qwen chat is available, the answer is rewritten from the retrieved passages."}
            </p>
            <form onSubmit={onAsk}>
              <label htmlFor="question">Question</label>
              <textarea
                id="question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask about a fact, definition, or passage in the trained documents"
                disabled={!canAskQuestion(quota.used, quota.limit)}
              />
              <div className="row">
                <button
                  type="submit"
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
              {answer && hits.length > 0 ? (
                <span className="answer-meta">
                  {hits.length} cited {hits.length === 1 ? "passage" : "passages"}
                </span>
              ) : null}
            </div>
            {answer ? (
              <div
                className="answer-scroll"
                tabIndex={0}
                aria-label="Answer and cited passages"
              >
                <p className="answer">{answer}</p>
                {hits.length > 0 ? (
                  <ol className="hits">
                    {hits.map((hit) => (
                      <li key={hit.chunk_id}>
                        <span>
                          1500-d {hit.similarity_1500.toFixed(3)} · 256-d{" "}
                          {hit.similarity_256.toFixed(3)}
                        </span>
                        <p>{hit.body}</p>
                      </li>
                    ))}
                  </ol>
                ) : null}
              </div>
            ) : (
              <p className="empty">
                Ask a question after training to see the rewritten answer and retrieved passages
                here.
              </p>
            )}
          </section>
        </div>
      </div>

      <footer className="note">
        Résumé project. Britannica weights and third-party model credentials are not stored
        in this repository. Daily questions are counted per session cookie, not per named
        account.
      </footer>
      <div className="page-scroll-end" aria-hidden="true" />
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
