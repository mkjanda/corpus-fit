import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import {
  DEFAULT_PCA_CHUNK_THRESHOLD,
  buildChunkNotice,
  estimateChunksFromCharacters,
  fileChunkCount,
  parseChunkCounts,
  pcaThresholdExplanation,
  resolvePcaChunkThreshold,
} from "../lib/chunk-notice";
import { isLegacyEncoder } from "../lib/encoder-artifacts";
import { restoreSessionCorpus } from "../lib/session-corpus";

const counts = { 128: 24_000, 512: 10_000 };

describe("PCA-256 chunk threshold notice", () => {
  it("explains the default threshold", () => {
    assert.equal(DEFAULT_PCA_CHUNK_THRESHOLD, 10_000);
    assert.match(pcaThresholdExplanation(10_000), /over 10,000 chunks use PCA-256/);
    assert.equal(resolvePcaChunkThreshold(undefined), 10_000);
    assert.equal(resolvePcaChunkThreshold(50), 50);
  });

  it("recomputes the estimate and status for each selected chunk size", () => {
    const file = { pages: 100, chunkCounts: counts, documentType: "narrative" as const };
    const notice = (chunkSize: 128 | 512) =>
      buildChunkNotice({ pending: [{ ...file, chunkSize }], trainedCount: null, trained: false });

    const small = notice(128);
    assert.equal(small.kind, "estimate");
    assert.equal(small.count, 24_000);
    assert.equal(small.exceeds, true);
    assert.match(small.message, /^Estimated 24,000 chunks at 128 tokens per chunk\. This exceeds/);

    const large = notice(512);
    assert.equal(large.count, 10_000);
    assert.equal(large.exceeds, false);
    assert.match(large.message, /512 tokens per chunk\. This does not exceed the 10,000-chunk threshold/);

    for (const documentType of ["narrative", "web_page", "analytical"] as const) {
      const preset = buildChunkNotice({
        pending: [{ ...file, documentType }],
        trainedCount: null,
        trained: false,
      });
      assert.equal(preset.count, 24_000);
    }
  });

  it("falls back to a length-based estimate that also follows chunk size", () => {
    const characters = 4_000_000;
    assert.equal(fileChunkCount({ pages: 1, characters, documentType: "narrative" }), 10_417);
    assert.equal(estimateChunksFromCharacters(characters, 512), 2_604);
    assert.equal(fileChunkCount({ pages: 1, characters, documentType: "analytical", chunkSize: 512 }), 2_604);
    assert.equal(fileChunkCount({ pages: 1, documentType: "narrative" }), 8);
    assert.equal(estimateChunksFromCharacters(0, 128), 0);
  });

  it("adds new files to a trained collection and shows the actual count after training", () => {
    const actual = buildChunkNotice({ pending: [], trainedCount: 10_500, trained: true });
    assert.equal(actual.kind, "actual");
    assert.match(actual.message, /^Trained collection: 10,500 chunks\. Above the 10,000-chunk threshold/);

    const small = buildChunkNotice({ pending: [], trainedCount: 12, trained: true });
    assert.equal(small.exceeds, false);
    assert.match(small.message, /search the full embeddings directly/);

    const incremental = buildChunkNotice({
      pending: [{ pages: 1, chunkCounts: counts, documentType: "analytical", chunkSize: 512 }],
      trainedCount: 12,
      trained: true,
    });
    assert.equal(incremental.count, 10_012);
    assert.equal(incremental.exceeds, true);
    assert.match(incremental.message, /12 chunks trained plus 10,000 new/);

    assert.match(
      buildChunkNotice({ pending: [], trainedCount: 12, trained: true, legacy: true }).message,
      /older autoencoder/,
    );
    assert.equal(buildChunkNotice({ pending: [], trainedCount: null, trained: false }).kind, "empty");
  });

  it("rejects incomplete preview rows", () => {
    assert.deepEqual(parseChunkCounts(counts), counts);
    assert.equal(parseChunkCounts(null), null);
    assert.equal(parseChunkCounts({ 128: 3 }), null);
  });

  it("restores the trained chunk count and legacy status on reload", async () => {
    const state = await restoreSessionCorpus("s", {
      isDatabaseConfigured: () => true,
      pruneExpiredSessionCorpora: async () => [],
      listCorporaForSession: async () => [{ id: 7, session_id: "s", last_access: new Date() }],
      loadDocumentsForCorpus: async () => [{ id: 1, filename: "a.md", page_count: 1 }],
      corpusHasProjectedChunks: async () => false,
      encoderExists: () => true,
      touchCorpusAccess: async () => true,
      countProjectedChunks: async () => 321,
      isLegacyEncoder: () => true,
    });
    assert.equal(state.corpus?.chunkCount, 321);
    assert.equal(state.corpus?.legacyEncoder, true);
  });

  it("detects legacy encoder files", () => {
    const root = mkdtempSync(path.join(tmpdir(), "encoders-"));
    try {
      writeFileSync(path.join(root, "2.npz"), "PK w0.npy");
      writeFileSync(path.join(root, "3.npz"), "PK w0.npy pca_mean.npy");
      assert.equal(isLegacyEncoder(2, root), true);
      assert.equal(isLegacyEncoder(3, root), false);
      assert.equal(isLegacyEncoder(4, root), false);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
