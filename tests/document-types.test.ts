import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { describe, it } from "node:test";
import { POST as postIncrement } from "../app/api/train/increment/route";
import { POST as postTrain } from "../app/api/train/route";
import {
  CHUNK_SIZE_NOTE,
  CHUNK_SIZE_OPTIONS,
  DEFAULT_CHUNK_SIZE,
  chunkOverlap,
  normalizeChunkSize,
  parseChunkSizesFromForm,
  DEFAULT_DOCUMENT_TYPE,
  DOCUMENT_TYPE_OPTIONS,
  DOCUMENT_TYPE_PRESETS,
  chunkWindowSummary,
  normalizeDocumentType,
  parseDocumentTypesFromForm,
} from "../lib/document-types";
import { buildCollectionFormData, closePythonDispatchers } from "../lib/python-service";

describe("document type chunking presets", () => {
  it("defaults Narrative, Web Page, and Analytical to 128 tokens with 25% overlap", () => {
    assert.equal(DEFAULT_DOCUMENT_TYPE, "narrative");
    assert.deepEqual(DOCUMENT_TYPE_OPTIONS, ["narrative", "web_page", "analytical"]);
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.narrative, {
      label: "Narrative",
      tokens: 128,
      overlap: 32,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.web_page, {
      label: "Web Page",
      tokens: 128,
      overlap: 32,
    });
    assert.deepEqual(DOCUMENT_TYPE_PRESETS.analytical, {
      label: "Analytical",
      tokens: 128,
      overlap: 32,
    });
  });

  it("formats chunk window summaries with preset names and defaults to Narrative", () => {
    assert.equal(chunkWindowSummary(), "Narrative · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("narrative"), "Narrative · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("web_page"), "Web Page · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("analytical"), "Analytical · 128 tokens · 25% overlap");
    assert.equal(chunkWindowSummary("analytical", 512), "Analytical · 512 tokens · 25% overlap");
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

describe("chunk sizes", () => {
  it("offers only 128 and 512 tokens and defaults to 128", () => {
    assert.deepEqual(CHUNK_SIZE_OPTIONS, [128, 512]);
    assert.equal(DEFAULT_CHUNK_SIZE, 128);
    assert.equal(chunkOverlap(128), 32);
    assert.equal(chunkOverlap(512), 128);
    assert.match(CHUNK_SIZE_NOTE, /512-token chunks work better with large, analytical works/);
    assert.equal(normalizeChunkSize("512"), 512);
    for (const bad of [256, "256", "", "abc", 0, null]) {
      assert.throws(() => normalizeChunkSize(bad), /Chunk size must be 128 or 512 tokens/);
    }
  });

  it("parses omitted, repeated, and JSON chunk_sizes from FormData", () => {
    const types = ["narrative", "analytical"] as const;
    assert.deepEqual(parseChunkSizesFromForm(new FormData(), types), [128, 128]);

    const repeated = new FormData();
    repeated.append("chunk_sizes", "512");
    repeated.append("chunk_sizes", "128");
    assert.deepEqual(parseChunkSizesFromForm(repeated, types), [512, 128]);

    const encoded = new FormData();
    encoded.append("chunk_sizes", JSON.stringify([null, 512]));
    assert.deepEqual(parseChunkSizesFromForm(encoded, types), [128, 512]);

    const retired = new FormData();
    retired.append("chunk_sizes", JSON.stringify([128, 256]));
    assert.throws(() => parseChunkSizesFromForm(retired, types), /128 or 512/);
    assert.throws(() => parseChunkSizesFromForm(repeated, ["narrative"]), /must match uploaded file count/);
  });

  it("forwards chunk sizes from both training routes and rejects 256", async () => {
    const bodies: string[] = [];
    const server = http.createServer((req, res) => {
      const parts: Buffer[] = [];
      req.on("data", (part: Buffer) => parts.push(part));
      req.on("end", () => {
        bodies.push(Buffer.concat(parts).toString());
        res.writeHead(200, { "Content-Type": "application/x-ndjson" });
        res.end(`${JSON.stringify({ type: "done", percent: 100 })}\n`);
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
    const request = (size?: string) => {
      const form = new FormData();
      form.append("files", new File(["# Doc"], "doc.md", { type: "text/markdown" }));
      form.append("corpusId", "12");
      form.append("document_types", "analytical");
      if (size) {
        form.append("chunk_sizes", size);
      }
      return new Request("http://localhost/api/train", {
        method: "POST",
        body: form,
        headers: { cookie: "corpusfit_session=sess-1" },
      });
    };
    try {
      for (const post of [postTrain, postIncrement]) {
        bodies.length = 0;
        const rejected = await post(request("256"));
        assert.equal(rejected.status, 400);
        assert.equal(bodies.length, 0);

        await (await post(request("512"))).text();
        await (await post(request())).text();
        assert.match(bodies[0], /name="chunk_sizes"\r\n\r\n\[512\]/);
        assert.match(bodies[1], /name="chunk_sizes"\r\n\r\n\[128\]/);
      }
    } finally {
      await closePythonDispatchers();
      server.close();
      if (prevUrl === undefined) {
        delete process.env.PYTHON_SERVICE_URL;
      } else {
        process.env.PYTHON_SERVICE_URL = prevUrl;
      }
    }
  });
});
