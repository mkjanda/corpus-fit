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

const counts = { narrative: 24_000, web_page: 10_001, analytical: 10_000 };

describe("PCA-256 chunk threshold notice", () => {
  it("explains the default threshold", () => {
    assert.equal(DEFAULT_PCA_CHUNK_THRESHOLD, 10_000);
    assert.match(pcaThresholdExplanation(10_000), /over 10,000 chunks use PCA-256/);
    assert.equal(resolvePcaChunkThreshold(undefined), 10_000);
    assert.equal(resolvePcaChunkThreshold(50), 50);
  });

  it("recomputes the estimate and status for each selected chunk size", () => {
    const file = { pages: 100, chunkCounts: counts };
    const notice = (documentType: "narrative" | "web_page" | "analytical") =>
      buildChunkNotice({ pending: [{ ...file, documentType }], trainedCount: null, trained: false });

    const narrative = notice("narrative");
    assert.equal(narrative.kind, "estimate");
    assert.equal(narrative.count, 24_000);
    assert.equal(narrative.exceeds, true);
    assert.match(narrative.message, /^Estimated 24,000 chunks at 128 tokens per chunk\. This exceeds/);

    const webPage = notice("web_page");
    assert.equal(webPage.count, 10_001);
    assert.equal(webPage.exceeds, true);
    assert.match(webPage.message, /256 tokens per chunk/);

    const analytical = notice("analytical");
    assert.equal(analytical.count, 10_000);
    assert.equal(analytical.exceeds, false);
    assert.match(analytical.message, /512 tokens per chunk\. This does not exceed the 10,000-chunk threshold/);
  });

  it("falls back to a length-based estimate that also follows chunk size", () => {
    const characters = 4_000_000;
    assert.equal(fileChunkCount({ pages: 1, characters, documentType: "narrative" }), 10_417);
    assert.equal(estimateChunksFromCharacters(characters, "web_page"), 5_208);
    assert.equal(estimateChunksFromCharacters(characters, "analytical"), 2_604);
    assert.equal(fileChunkCount({ pages: 1, documentType: "narrative" }), 8);
    assert.equal(estimateChunksFromCharacters(0, "narrative"), 0);
  });

  it("adds new files to a trained collection and shows the actual count after training", () => {
    const actual = buildChunkNotice({ pending: [], trainedCount: 10_500, trained: true });
    assert.equal(actual.kind, "actual");
    assert.match(actual.message, /^Trained collection: 10,500 chunks\. Above the 10,000-chunk threshold/);

    const small = buildChunkNotice({ pending: [], trainedCount: 12, trained: true });
    assert.equal(small.exceeds, false);
    assert.match(small.message, /search the full embeddings directly/);

    const incremental = buildChunkNotice({
      pending: [{ pages: 1, chunkCounts: counts, documentType: "analytical" }],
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
    assert.equal(parseChunkCounts({ narrative: 3 }), null);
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
