import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ACCEPTED_EXTENSIONS,
  CHARS_PER_PAGE,
  FILE_INPUT_ACCEPT,
  PAGE_LIMIT,
  QUESTION_DAILY_LIMIT,
  UNSUPPORTED_FILE_MESSAGE,
  canAskQuestion,
  countPdfPagesFromBytes,
  estimatePagesFromText,
  findUnsupportedFilenames,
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

  it("estimates .tab content at 3000 characters per page", () => {
    const shortTab = "Term\tDefinition\nPiston\tEngine cylinder component\n";
    assert.equal(estimatePagesFromText(shortTab), 1);

    const exactOnePage = "a\tb\n".repeat(CHARS_PER_PAGE / 4);
    assert.equal(exactOnePage.trim().length, CHARS_PER_PAGE - 1);
    assert.equal(estimatePagesFromText(exactOnePage), 1);

    const overOnePage = "a".repeat(CHARS_PER_PAGE) + "\textra";
    assert.equal(estimatePagesFromText(overOnePage), 2);
  });

  it("counts PDF page objects and ignores the Pages tree node", () => {
    const pdf = "%PDF-1.4\n1 0 obj << /Type /Pages /Count 2 >>\n2 0 obj << /Type /Page >>\n3 0 obj << /Type /Page >>\n";
    const bytes = new TextEncoder().encode(pdf);
    assert.equal(countPdfPagesFromBytes(bytes), 2);
  });

  it("enforces the 2500-page collection cap", () => {
    assert.equal(PAGE_LIMIT, 2500);
    assert.equal(totalPages([750, 875, 875]), 2500);
    assert.equal(isOverPageLimit(2500), false);
    assert.equal(isOverPageLimit(2501), true);
  });

  it("counts already trained pages toward the same 2500-page collection cap", () => {
    assert.equal(combinedPageTotal(2498, 2), 2500);
    assert.equal(isOverPageLimit(combinedPageTotal(2498, 2)), false);
    assert.equal(isOverPageLimit(combinedPageTotal(2498, 3)), true);
  });

  it("accepts only the documented upload types including .tab case-insensitively", () => {
    assert.ok(ACCEPTED_EXTENSIONS.includes(".tab"));
    assert.ok(FILE_INPUT_ACCEPT.split(",").includes(".tab"));
    assert.match(UNSUPPORTED_FILE_MESSAGE, /\.tab/);
    assert.equal(isAcceptedFilename("notes.md"), true);
    assert.equal(isAcceptedFilename("paper.PDF"), true);
    assert.equal(isAcceptedFilename("catalog.tab"), true);
    assert.equal(isAcceptedFilename("CATALOG.TAB"), true);
    assert.equal(isAcceptedFilename("archive.Tab"), true);
    assert.equal(isAcceptedFilename("sheet.xlsx"), false);
    assert.equal(isAcceptedFilename("README"), false);
    assert.deepEqual(
      findUnsupportedFilenames([
        { name: "notes.md" },
        { name: "catalog.tab" },
        { name: "CATALOG.TAB" },
        { name: "sheet.xlsx" },
      ]),
      ["sheet.xlsx"],
    );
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
