import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DEFAULT_DOCUMENT_TYPE,
  DOCUMENT_TYPE_OPTIONS,
  DOCUMENT_TYPE_PRESETS,
  chunkWindowSummary,
  normalizeDocumentType,
  parseDocumentTypesFromForm,
} from "../lib/document-types";
import { buildCollectionFormData } from "../lib/python-service";

describe("document type chunking presets", () => {
  it("defines Narrative (default 128), Web Page (256), and Analytical (512) with 25% overlap", () => {
    assert.equal(DEFAULT_DOCUMENT_TYPE, "narrative");
    assert.deepEqual(DOCUMENT_TYPE_OPTIONS, ["narrative", "web_page", "analytical"]);
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.narrative, {
      label: "Narrative",
      tokens: 128,
      overlap: 32,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.web_page, {
      label: "Web Page",
      tokens: 256,
      overlap: 64,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.analytical, {
      label: "Analytical",
      tokens: 512,
      overlap: 128,
    });
  });

  it("formats chunk window summaries with preset names and defaults to Narrative", () => {
    assert.equal(chunkWindowSummary(), "Narrative · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("narrative"), "Narrative · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("web_page"), "Web Page · 256 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("analytical"), "Analytical · 512 tokens · 25% overlap");
  });

  it("normalizes canonical ids, defaults to narrative, and accepts backwards-compatible aliases", () => {
    assert.equal(normalizeDocumentType(null), "narrative");
    assert.equal(normalizeDocumentType(undefined), "narrative");
    assert.equal(normalizeDocumentType(""), "narrative");
    assert.equal(normalizeDocumentType("unspecified"), "narrative");
    assert.equal(normalizeDocumentType("Narrative"), "narrative");
    assert.equal(normalizeDocumentType("fiction"), "narrative");
    assert.equal(normalizeDocumentType("web_page"), "web_page");
    assert.equal(normalizeDocumentType("webpage"), "web_page");
    assert.equal(normalizeDocumentType("Web-Page"), "web_page");
    assert.equal(normalizeDocumentType("Web Page"), "web_page");
    assert.equal(normalizeDocumentType(" analytical "), "analytical");
    assert.equal(normalizeDocumentType("nonfiction"), "analytical");
    assert.equal(normalizeDocumentType("non-fiction"), "analytical");
    assert.throws(() => normalizeDocumentType("poetry"), /Unsupported document type/);
  });

  it("parses omitted, repeated, and JSON document_types from FormData", () => {
    const omitted = new FormData();
    assert.deepEqual(parseDocumentTypesFromForm(omitted, 2), ["narrative", "narrative"]);

    const repeated = new FormData();
    repeated.append("document_types", "narrative");
    repeated.append("document_types", "web-page");
    repeated.append("document_types", "analytical");
    assert.deepEqual(parseDocumentTypesFromForm(repeated, 3), [
      "narrative",
      "web_page",
      "analytical",
    ]);

    const encoded = new FormData();
    encoded.append("document_types", JSON.stringify(["analytical", null, "webpage"]));
    assert.deepEqual(parseDocumentTypesFromForm(encoded, 3), [
      "analytical",
      "narrative",
      "web_page",
    ]);

    const legacy = new FormData();
    legacy.append("document_types", JSON.stringify(["fiction", "nonfiction"]));
    assert.deepEqual(parseDocumentTypesFromForm(legacy, 2), ["narrative", "analytical"]);

    const mismatch = new FormData();
    mismatch.append("document_types", "narrative");
    assert.throws(() => parseDocumentTypesFromForm(mismatch, 2), /must match uploaded file count/);

    const invalid = new FormData();
    invalid.append("document_types", "essay");
    assert.throws(() => parseDocumentTypesFromForm(invalid, 1), /Unsupported document type/);
  });

  it("serializes per-document types for both build and increment Python requests", () => {
    const fileA = new File(["chapter one"], "novel.md", { type: "text/markdown" });
    const fileB = new File(["article page"], "page.md", { type: "text/markdown" });
    const fileC = new File(["handbook notes"], "guide.md", { type: "text/markdown" });

    const buildForm = buildCollectionFormData({
      sessionId: "sess-1",
      files: [fileA, fileB, fileC],
      documentTypes: ["narrative", "web_page", "analytical"],
    });
    assert.equal(buildForm.get("session_id"), "sess-1");
    assert.equal(buildForm.get("corpus_id"), null);
    assert.equal(buildForm.getAll("files").length, 3);
    assert.equal(
      buildForm.get("document_types"),
      JSON.stringify(["narrative", "web_page", "analytical"]),
    );

    const incrementForm = buildCollectionFormData({
      sessionId: "sess-1",
      corpusId: 42,
      files: [fileC],
      documentTypes: ["analytical"],
    });
    assert.equal(incrementForm.get("corpus_id"), "42");
    assert.equal(incrementForm.get("document_types"), JSON.stringify(["analytical"]));
  });
});
