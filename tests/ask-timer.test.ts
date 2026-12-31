import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import {
  ASK_ELAPSED_TICK_MS,
  elapsedAskSeconds,
  formatAskElapsed,
} from "../lib/ask-timer";

describe("ask elapsed timer", () => {
  it("counts whole seconds from the ask start time", () => {
    assert.equal(ASK_ELAPSED_TICK_MS, 1000);
    assert.equal(elapsedAskSeconds(1_000, 1_000), 0);
    assert.equal(elapsedAskSeconds(1_000, 1_999), 0);
    assert.equal(elapsedAskSeconds(1_000, 2_000), 1);
    assert.equal(elapsedAskSeconds(1_000, 4_500), 3);
  });

  it("stays at zero for invalid or reversed timestamps", () => {
    assert.equal(elapsedAskSeconds(Number.NaN, 2_000), 0);
    assert.equal(elapsedAskSeconds(2_000, Number.NaN), 0);
    assert.equal(elapsedAskSeconds(2_000, 1_000), 0);
  });

  it("formats the elapsed seconds for the ask area", () => {
    assert.equal(formatAskElapsed(0), "0s elapsed");
    assert.equal(formatAskElapsed(1), "1s elapsed");
    assert.equal(formatAskElapsed(12.9), "12s elapsed");
    assert.equal(formatAskElapsed(-3), "0s elapsed");
  });

  it("shows the counter in the ask panel and keeps ask fetches on the base path", () => {
    const page = readFileSync(path.join(__dirname, "../app/page.tsx"), "utf8");
    const askPanelStart = page.indexOf('aria-labelledby="ask-heading"');
    const askPanelEnd = page.indexOf('aria-labelledby="answer-heading"');
    assert.ok(askPanelStart >= 0 && askPanelEnd > askPanelStart);
    const askPanel = page.slice(askPanelStart, askPanelEnd);
    assert.match(askPanel, /<AskElapsedTimer seconds=\{askElapsedSeconds\} \/>/);
    assert.match(askPanel, /\{asking \? <AskElapsedTimer/);
    assert.match(page, /fetch\(withBasePath\("\/api\/ask"\)/);
    assert.doesNotMatch(page, /fetch\(\s*["'`]\/api\/ask/);
  });
});
