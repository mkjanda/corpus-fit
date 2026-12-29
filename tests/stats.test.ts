import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatAskAnswer, formatRetrievalStages, retrievalStatsLogs } from "../lib/ask-answer";
import { isTrainStatsSummary, parseTrainStreamLine } from "../lib/train-stream";

describe("retrievalStatsLogs", () => {
  it("returns the summary followed by any warnings", () => {
    const entries = retrievalStatsLogs({
      summary: "pass256=1.20% worst_rank256=95/100",
      warnings: ["A kept hit ranks 95 of 100"],
    });
    assert.deepEqual(entries, [
      { level: "info", message: "Retrieval stats: pass256=1.20% worst_rank256=95/100" },
      { level: "warn", message: "Retrieval stats warning: A kept hit ranks 95 of 100." },
    ]);
  });

  it("ignores missing or empty statistics", () => {
    assert.deepEqual(retrievalStatsLogs(null), []);
    assert.deepEqual(retrievalStatsLogs(undefined), []);
    assert.deepEqual(retrievalStatsLogs({}), []);
    assert.deepEqual(retrievalStatsLogs({ summary: "  ", warnings: [""] }), []);
  });
});

describe("train stream statistics", () => {
  it("keeps stats on stream events and flags only log summaries", () => {
    const stats = { variance_explained: 0.5 };
    const log = parseTrainStreamLine(JSON.stringify({ type: "log", level: "warn", stats }));
    assert.ok(log);
    assert.deepEqual(log.stats, stats);
    assert.equal(log.level, "warn");
    assert.equal(isTrainStatsSummary(log), true);
    assert.equal(isTrainStatsSummary({ type: "done", stats }), false);
    assert.equal(isTrainStatsSummary({ type: "log", message: "plain" }), false);
  });
});

describe("PCA retrieval reporting", () => {
  it("describes both PCA retrieval paths and the legacy cascade", () => {
    assert.equal(
      formatRetrievalStages({ retrievalPath: "pca256->full", candidates: 200, corpusChunks: 12000, manifoldThreshold: null }),
      "PCA-256 top 200 of 12000 corpus chunks -> full-vector re-rank",
    );
    assert.equal(
      formatRetrievalStages({ retrievalPath: "full", candidates: 42, corpusChunks: 42, manifoldThreshold: null }),
      "exact full-vector search of 42 corpus chunks",
    );
    assert.equal(
      formatRetrievalStages({ retrievalPath: "256d->full", candidates: 4, corpusChunks: 10, manifoldThreshold: 0.45 }),
      "256-d (>= 0.45): 4 of 10 corpus chunks",
    );
  });

  it("does not mention a cosine cutoff for empty PCA results", () => {
    const answer = formatAskAnswer({
      question: "q",
      hits: [],
      stub: false,
      retrievalPath: "pca256->full",
      manifoldThreshold: null,
    });
    assert.doesNotMatch(answer, /0\.45/);
  });
});
