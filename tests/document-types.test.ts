import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DOCUMENT_TYPE_PRESETS,
  chunkWindowSummary,
  normalizeDocumentType,
  parseDocumentTypesFromForm,
  toggleDocumentType,
} from "../lib/document-types";
import { buildCollectionFormData } from "../lib/python-service";

describe("document type chunking presets", () => {
  it("defines 128/256/512 token windows with 25% overlap", () => {
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.fiction, {
      label: "Fiction",
      tokens: 128,
      overlap: 32,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.unspecified, {
      label: "Unspecified",
      tokens: 256,
      overlap: 64,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.nonfiction, {
      label: "Nonfiction",
      tokens: 512,
      overlap: 128,
    });
  });

  it("toggles an active radio back to unspecified and formats summaries", () => {
    assert.equal(toggleDocumentType(null, "fiction"), "fiction");
    assert.equal(toggleDocumentType("fiction", "fiction"), null);
    assert.equal(toggleDocumentType("fiction", "nonfiction"), "nonfiction");
    assert.equal(chunkWindowSummary(null), "Default · 256 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("fiction"), "128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("nonfiction"), "512 tokens · 25% overlap");
  });

  it("normalizes and validates document type values", () => {
    assert.equal(normalizeDocumentType(null), null);
    assert.equal(normalizeDocumentType(""), null);
    assert.equal(normalizeDocumentType("unspecified"), null);
    assert.equal(normalizeDocumentType("Fiction"), "fiction");
    assert.equal(normalizeDocumentType(" nonfiction "), "nonfiction");
    assert.throws(() => normalizeDocumentType("poetry"), /Unsupported document type/);
  });

  it("parses omitted, repeated, and JSON document_types from FormData", () => {
    const omitted = new FormData();
    assert.deepEqual(parseDocumentTypesFromForm(omitted, 2), [null, null]);

    const repeated = new FormData();
    repeated.append("document_types", "fiction");
    repeated.append("document_types", "");
    repeated.append("document_types", "nonfiction");
    assert.deepEqual(parseDocumentTypesFromForm(repeated, 3), ["fiction", null, "nonfiction"]);

    const encoded = new FormData();
    encoded.append("document_types", JSON.stringify(["nonfiction", null]));
    assert.deepEqual(parseDocumentTypesFromForm(encoded, 2), ["nonfiction", null]);

    const mismatch = new FormData();
    mismatch.append("document_types", "fiction");
    assert.throws(() => parseDocumentTypesFromForm(mismatch, 2), /must match uploaded file count/);

    const invalid = new FormData();
    invalid.append("document_types", "essay");
    assert.throws(() => parseDocumentTypesFromForm(invalid, 1), /Unsupported document type/);
  });

  it("serializes per-document types for both build and increment Python requests", () => {
    const fileA = new File(["chapter one"], "novel.md", { type: "text/markdown" });
    const fileB = new File(["handbook notes"], "guide.md", { type: "text/markdown" });

    const buildForm = buildCollectionFormData({
      sessionId: "sess-1",
      files: [fileA, fileB],
      documentTypes: ["fiction", null],
    });
    assert.equal(buildForm.get("session_id"), "sess-1");
    assert.equal(buildForm.get("corpus_id"), null);
    assert.equal(buildForm.getAll("files").length, 2);
    assert.equal(buildForm.get("document_types"), JSON.stringify(["fiction", null]));

    const incrementForm = buildCollectionFormData({
      sessionId: "sess-1",
      corpusId: 42,
      files: [fileB],
      documentTypes: ["nonfiction"],
    });
    assert.equal(incrementForm.get("corpus_id"), "42");
    assert.equal(incrementForm.get("document_types"), JSON.stringify(["nonfiction"]));
  });
});
