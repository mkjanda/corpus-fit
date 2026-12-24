"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

type Verbosity = "minimal" | "normal" | "debug";
type Stage = "ingest" | "embed" | "train" | "project" | "retrieve" | "debug";

type LogEntry = {
  id: number;
  stage: Stage;
  level: Verbosity;
  message: string;
};

type Health = {
  ok: boolean;
  python: { reachable: boolean; detail: string };
  databaseConfigured: boolean;
};

const LEVEL_RANK: Record<Verbosity, number> = {
  minimal: 0,
  normal: 1,
  debug: 2,
};

export default function HomePage() {
  const [question, setQuestion] = useState("");
  const [collection, setCollection] = useState("britannica");
  const [verbosity, setVerbosity] = useState<Verbosity>("normal");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);

  const visibleLog = useMemo(
    () =>
      log.filter((entry) => LEVEL_RANK[entry.level] <= LEVEL_RANK[verbosity]),
    [log, verbosity],
  );

  function append(stage: Stage, level: Verbosity, message: string) {
    setLog((prev) => [
      ...prev,
      { id: prev.length + 1, stage, level, message },
    ]);
  }

  useEffect(() => {
    fetch("/api/session", { method: "POST" }).catch(() => undefined);
    fetch("/api/health")
      .then((res) => res.json())
      .then((data: Health) => setHealth(data))
      .catch(() =>
        setHealth({
          ok: false,
          python: { reachable: false, detail: "health check failed" },
          databaseConfigured: false,
        }),
      );
  }, []);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || busy) {
      return;
    }
    setBusy(true);
    setAnswer("");
    append("retrieve", "minimal", `Question submitted against ${collection}.`);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, collection }),
      });
      const data = await response.json();
      for (const entry of data.log || []) {
        append(entry.stage, entry.level, entry.message);
      }
      setAnswer(data.answer || data.error || "No answer returned.");
    } catch (error) {
      const message = error instanceof Error ? error.message : "request failed";
      append("debug", "debug", message);
      setAnswer("The question could not be processed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main>
      <h1>CorpusFit</h1>
      <p className="lede">
        Ask a question against the 1911 Encyclopædia Britannica or a collection
        you upload. Retrieval uses a 256-dimensional manifold, then re-ranks
        with the original 1500-dimensional embeddings.
      </p>

      <section className="panel">
        <p className="status">
          Python service:{" "}
          {health
            ? health.python.reachable
              ? "reachable"
              : `not reachable (${health.python.detail})`
            : "checking…"}
          {" · "}
          Database:{" "}
          {health
            ? health.databaseConfigured
              ? "configured"
              : "not configured"
            : "checking…"}
        </p>
      </section>

      <section className="panel">
        <form onSubmit={onSubmit}>
          <label htmlFor="collection">Collection</label>
          <select
            id="collection"
            value={collection}
            onChange={(event) => setCollection(event.target.value)}
          >
            <option value="britannica">1911 Encyclopædia Britannica</option>
            <option value="user">User collection (not built yet)</option>
          </select>

          <div className="row">
            <div>
              <label htmlFor="question">Question</label>
              <textarea
                id="question"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask about a passage or topic"
              />
            </div>
          </div>

          <div className="row">
            <button type="submit" disabled={busy}>
              {busy ? "Working…" : "Ask"}
            </button>
          </div>
        </form>
      </section>

      {answer ? (
        <section className="panel">
          <h2>Answer</h2>
          <p className="answer">{answer}</p>
        </section>
      ) : null}

      <section className="panel">
        <div className="log-toolbar">
          <strong>Activity log</strong>
          <label>
            Verbosity{" "}
            <select
              value={verbosity}
              onChange={(event) =>
                setVerbosity(event.target.value as Verbosity)
              }
            >
              <option value="minimal">minimal</option>
              <option value="normal">normal</option>
              <option value="debug">debug</option>
            </select>
          </label>
        </div>
        <div className="log" aria-live="polite">
          {visibleLog.length === 0 ? (
            <p className="log-entry debug">No activity yet.</p>
          ) : (
            visibleLog.map((entry) => (
              <p key={entry.id} className={`log-entry ${entry.stage}`}>
                [{entry.stage}] {entry.message}
              </p>
            ))
          )}
        </div>
      </section>

      <footer className="note">
        Résumé project skeleton. Britannica encoder weights, the Britannica
        index, and third-party model credentials are supplied separately and
        are not stored in this repository.
      </footer>
    </main>
  );
}
