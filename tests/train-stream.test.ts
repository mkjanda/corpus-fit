import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  EMPTY_EMBEDDING_PROGRESS,
  createEmbeddingProgressStore,
  embeddingProgressPercent,
  formatEmbeddingProgressLabel,
  isEmbeddingProgressEvent,
  isHeartbeatEvent,
  parseTrainStreamLine,
  shouldLogTrainEvent,
} from "../lib/train-stream";

describe("train NDJSON stream event parsing and filtering", () => {
  it("parses valid NDJSON lines and skips blank lines", () => {
    assert.equal(parseTrainStreamLine(""), null);
    assert.equal(parseTrainStreamLine("   \n"), null);
    const parsed = parseTrainStreamLine(
      JSON.stringify({
        type: "progress",
        stage: "embedding",
        completed: 42,
        total: 120,
        percent: 25,
        filename: "corpus.md",
      }),
    );
    assert.ok(parsed);
    assert.equal(isEmbeddingProgressEvent(parsed), true);
    assert.equal(isHeartbeatEvent(parsed), false);
    assert.equal(shouldLogTrainEvent(parsed), false);
  });

  it("keeps heartbeats and per-chunk embedding events out of the Developer Log", () => {
    assert.equal(shouldLogTrainEvent({ type: "heartbeat", elapsed_ms: 15000 }), false);
    assert.equal(
      shouldLogTrainEvent({
        type: "progress",
        stage: "embedding",
        completed: 10,
        total: 100,
        message: "ignored even if present",
      }),
      false,
    );
    assert.equal(
      shouldLogTrainEvent({
        type: "progress",
        stage: "train",
        level: "info",
        percent: 60,
        message: "Training epoch 1/25: reconstruction loss 0.012345.",
      }),
      true,
    );
    assert.equal(
      shouldLogTrainEvent({
        type: "error",
        stage: "train",
        level: "error",
        message: "Training failed.",
      }),
      true,
    );
  });

  it("formats chunk progress labels and percentages cleanly", () => {
    assert.equal(embeddingProgressPercent(42, 120), 35);
    assert.equal(embeddingProgressPercent(0, 0), 0);
    assert.equal(embeddingProgressPercent(150, 120), 100);
    assert.equal(embeddingProgressPercent(-5, 120), 0);

    assert.equal(formatEmbeddingProgressLabel(42, 120), "Embedded 42 / 120 chunks · 35%");
    assert.equal(formatEmbeddingProgressLabel(1, 1), "Embedded 1 / 1 chunk · 100%");
    assert.equal(
      formatEmbeddingProgressLabel(42500, 250000),
      "Embedded 42,500 / 250,000 chunks · 17%",
    );
    assert.equal(
      formatEmbeddingProgressLabel(40, 1280, true),
      "Embedded 40 / ~1,280 chunks · 3%",
    );
    assert.equal(
      formatEmbeddingProgressLabel(0, 1, true),
      "Embedded 0 / ~1 chunks · 0%",
    );
  });
});

describe("coalesced embedding progress store", () => {
  it("coalesces burst per-chunk updates into one notification per frame", () => {
    let nextId = 1;
    const frames = new Map<number, () => void>();
    const store = createEmbeddingProgressStore({
      scheduleFrame: (cb) => {
        const id = nextId++;
        frames.set(id, cb);
        return id;
      },
      cancelFrame: (id) => {
        frames.delete(id);
      },
    });

    let notifications = 0;
    const unsubscribe = store.subscribe(() => {
      notifications += 1;
    });

    for (let i = 1; i <= 50; i += 1) {
      store.update(i, 120, "handbook.md", true);
    }

    // No synchronous re-render storm during the burst; only one frame queued.
    assert.equal(notifications, 0);
    assert.equal(frames.size, 1);

    // Execute the single animation frame: notifies once with latest count (50).
    for (const cb of [...frames.values()]) {
      frames.clear();
      cb();
    }
    assert.equal(notifications, 1);
    assert.deepEqual(store.getSnapshot(), {
      active: true,
      completed: 50,
      total: 120,
      filename: "handbook.md",
      estimated: true,
    });

    // Final exact event switches estimated from true to false and flush() commits immediately.
    store.update(120, 120, "handbook.md", false);
    assert.equal(frames.size, 1);
    store.flush();
    assert.equal(frames.size, 0);
    assert.equal(notifications, 2);
    assert.deepEqual(store.getSnapshot(), {
      active: true,
      completed: 120,
      total: 120,
      filename: "handbook.md",
      estimated: false,
    });

    // reset() clears state cleanly between runs or on error.
    store.update(3, 10, "next.md");
    store.reset();
    assert.equal(frames.size, 0);
    assert.deepEqual(store.getSnapshot(), EMPTY_EMBEDDING_PROGRESS);

    unsubscribe();
  });
});
