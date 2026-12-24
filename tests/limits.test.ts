import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  PAGE_LIMIT,
  QUESTION_DAILY_LIMIT,
  canAskQuestion,
  countPdfPagesFromBytes,
  estimatePagesFromText,
  isAcceptedFilename,
  combinedPageTotal,
  isOverPageLimit,
  remainingQuestions,
  totalPages,
} from "../lib/limits";

describe("page limits", () => {
  it("estimates one page for short text and more pages past 3000 characters", () => {
    assert.equal(estimatePagesFromText("hello"), 1);
    assert.equal(estimatePagesFromText("a".repeat(3000)), 1);
    assert.equal(estimatePagesFromText("a".repeat(3001)), 2);
    assert.equal(estimatePagesFromText("   "), 0);
  });

  it("counts PDF page objects and ignores the Pages tree node", () => {
    const pdf = "%PDF-1.4\n1 0 obj << /Type /Pages /Count 2 >>\n2 0 obj << /Type /Page >>\n3 0 obj << /Type /Page >>\n";
    const bytes = new TextEncoder().encode(pdf);
    assert.equal(countPdfPagesFromBytes(bytes), 2);
  });

  it("enforces the 50-page collection cap", () => {
    assert.equal(PAGE_LIMIT, 50);
    assert.equal(totalPages([10, 20, 20]), 50);
    assert.equal(isOverPageLimit(50), false);
    assert.equal(isOverPageLimit(51), true);
  });

  it("counts already trained pages toward the same 50-page collection cap", () => {
    assert.equal(combinedPageTotal(48, 2), 50);
    assert.equal(isOverPageLimit(combinedPageTotal(48, 2)), false);
    assert.equal(isOverPageLimit(combinedPageTotal(48, 3)), true);
  });

  it("accepts only the documented upload types", () => {
    assert.equal(isAcceptedFilename("notes.md"), true);
    assert.equal(isAcceptedFilename("paper.PDF"), true);
    assert.equal(isAcceptedFilename("sheet.xlsx"), false);
  });
});

describe("daily question limit", () => {
  it("allows 20 questions and blocks the 21st", () => {
    assert.equal(QUESTION_DAILY_LIMIT, 20);
    assert.equal(canAskQuestion(0), true);
    assert.equal(canAskQuestion(19), true);
    assert.equal(canAskQuestion(20), false);
    assert.equal(remainingQuestions(20), 0);
    assert.equal(remainingQuestions(7), 13);
  });
});
