import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { filterLogs, type LogEntry } from "../lib/log";

const entries: LogEntry[] = [
  { id: 1, ts: "2026-12-24T00:00:00.000Z", level: "error", source: "train", message: "db down" },
  { id: 2, ts: "2026-12-24T00:00:01.000Z", level: "warn", source: "embed", message: "stub vectors" },
  { id: 3, ts: "2026-12-24T00:00:02.000Z", level: "info", source: "upload", message: "added notes.md" },
  { id: 4, ts: "2026-12-24T00:00:03.000Z", level: "debug", source: "pages", message: "estimate detail" },
];

describe("log verbosity filter", () => {
  it("shows only errors at error verbosity", () => {
    assert.deepEqual(
      filterLogs(entries, "error").map((entry) => entry.level),
      ["error"],
    );
  });

  it("shows errors and warnings at warn verbosity", () => {
    assert.deepEqual(
      filterLogs(entries, "warn").map((entry) => entry.level),
      ["error", "warn"],
    );
  });

  it("hides debug lines at info verbosity", () => {
    assert.deepEqual(
      filterLogs(entries, "info").map((entry) => entry.level),
      ["error", "warn", "info"],
    );
  });

  it("shows every level at debug verbosity", () => {
    assert.equal(filterLogs(entries, "debug").length, 4);
  });
});
