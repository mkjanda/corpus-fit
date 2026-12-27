import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  AskTargetError,
  BRITANNICA_CORPUS_ID,
  BRITANNICA_CORPUS_LABEL,
  isProtectedCorpusId,
  resolveAskTarget,
} from "../lib/corpus-sources";
import { POST as collectionPost } from "../app/api/collection/route";

describe("Britannica preset and corpus authorization", () => {
  it("allows querying Britannica (corpus #1) immediately without a user session corpus", () => {
    const resolved = resolveAskTarget({
      corpusSource: "britannica",
      cookieCorpusId: null,
    });
    assert.deepEqual(resolved, {
      corpusSource: "britannica",
      corpusId: BRITANNICA_CORPUS_ID,
      corpusLabel: BRITANNICA_CORPUS_LABEL,
    });

    const withExplicitOne = resolveAskTarget({
      corpusSource: "britannica",
      corpusId: 1,
      cookieCorpusId: null,
    });
    assert.equal(withExplicitOne.corpusId, 1);
    assert.equal(withExplicitOne.corpusSource, "britannica");
  });

  it("rejects unauthorized arbitrary corpus IDs for both user and Britannica sources", () => {
    // Arbitrary corpus ID with no session corpus cookie
    assert.throws(
      () =>
        resolveAskTarget({
          corpusSource: "user",
          corpusId: 99,
          cookieCorpusId: null,
        }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 403,
    );

    // Arbitrary corpus ID not matching the session cookie
    assert.throws(
      () =>
        resolveAskTarget({
          corpusSource: "user",
          corpusId: 42,
          cookieCorpusId: 7,
        }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 403,
    );

    // Non-1 corpus ID under Britannica preset
    assert.throws(
      () =>
        resolveAskTarget({
          corpusSource: "britannica",
          corpusId: 2,
          cookieCorpusId: 2,
        }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 403,
    );

    // Corpus #1 cannot be queried as a user corpus without selecting Britannica
    assert.throws(
      () =>
        resolveAskTarget({
          corpusSource: "user",
          corpusId: 1,
          cookieCorpusId: 1,
        }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 403,
    );

    // Unknown corpusSource values fail with 400
    assert.throws(
      () =>
        resolveAskTarget({
          corpusSource: "arbitrary",
          corpusId: 5,
          cookieCorpusId: 5,
        }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 400,
    );
  });

  it("allows querying the user's own session collection and prompts training when none exists", () => {
    const resolved = resolveAskTarget({
      corpusSource: "user",
      corpusId: 14,
      cookieCorpusId: 14,
    });
    assert.deepEqual(resolved, {
      corpusSource: "user",
      corpusId: 14,
      corpusLabel: "Collection 14",
    });

    const fromCookieOnly = resolveAskTarget({
      cookieCorpusId: 14,
    });
    assert.equal(fromCookieOnly.corpusId, 14);

    assert.throws(
      () => resolveAskTarget({ corpusSource: "user", cookieCorpusId: null }),
      (error: unknown) =>
        error instanceof AskTargetError && error.status === 400,
    );
  });

  it("protects corpus #1 from being claimed via /api/collection", async () => {
    assert.equal(isProtectedCorpusId(1), true);
    assert.equal(isProtectedCorpusId(2), false);

    const blocked = await collectionPost(
      new Request("http://localhost/api/collection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ corpusId: 1 }),
      }),
    );
    assert.equal(blocked.status, 403);
    const payload = (await blocked.json()) as { error?: string };
    assert.match(payload.error || "", /read-only/i);

    const allowed = await collectionPost(
      new Request("http://localhost/api/collection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ corpusId: 7 }),
      }),
    );
    assert.equal(allowed.status, 200);
  });
});
