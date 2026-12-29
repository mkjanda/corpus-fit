import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatDuplicateReport, parseDuplicateReport, parseTrainStreamLine } from "../lib/train-stream";

describe("duplicate chunk report", () => {
  it("reads the report from a training event", () => {
    const event = parseTrainStreamLine(
      JSON.stringify({
        type: "log",
        stage: "dedupe",
        duplicates: {
          total_chunks: 2000,
          removed_chunks: 500,
          exact_chunks: 300,
          near_chunks: 200,
          skipped_documents: 2,
        },
      }),
    );
    const report = parseDuplicateReport(event?.duplicates);
    assert.ok(report);
    assert.equal(
      formatDuplicateReport(report),
      "Removed 500 duplicate chunks of 2,000 (25%) before embedding: 300 exact, 200 near. " +
        "2 fully duplicated documents were skipped.",
    );
  });

  it("formats single, tiny, and empty removals", () => {
    const one = parseDuplicateReport({ total_chunks: 1000, removed_chunks: 1, exact_chunks: 1 });
    assert.ok(one);
    assert.equal(
      formatDuplicateReport(one),
      "Removed 1 duplicate chunk of 1,000 (<1%) before embedding: 1 exact, 0 near.",
    );
    const none = parseDuplicateReport({ total_chunks: 4, removed_chunks: 0 });
    assert.ok(none);
    assert.equal(formatDuplicateReport(none), "No duplicate chunks found in 4 chunks.");
  });

  it("ignores missing or malformed reports", () => {
    for (const value of [undefined, null, {}, "x", { total_chunks: 2, removed_chunks: 3 }]) {
      assert.equal(parseDuplicateReport(value), null);
    }
  });
});
