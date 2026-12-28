import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import { GET as sessionGet } from "../app/api/session/route";
import { SESSION_COOKIE } from "../lib/session";
import {
  handleSessionGet,
  restoreSessionCorpus,
  setSessionCorpusDepsForTests,
  type SessionCorpusDeps,
} from "../lib/session-corpus";
import type { CorpusDocumentRow, CorpusRow } from "../lib/db";

type StoreCorpus = CorpusRow & {
  documents: CorpusDocumentRow[];
  trained: boolean;
};

function fakeDeps(store: {
  corpora: StoreCorpus[];
  pruned: number[];
  touched: Array<{ corpusId: number; sessionId: string }>;
}): SessionCorpusDeps {
  return {
    isDatabaseConfigured: () => true,
    pruneExpiredSessionCorpora: async () => store.pruned,
    listCorporaForSession: async (sessionId: string) =>
      store.corpora.filter(
        (row) => row.session_id === sessionId && row.id !== 1,
      ),
    loadDocumentsForCorpus: async (corpusId: number) => {
      const match = store.corpora.find((row) => row.id === corpusId);
      return match ? match.documents : [];
    },
    corpusHasProjectedChunks: async (corpusId: number) => {
      const match = store.corpora.find((row) => row.id === corpusId);
      return Boolean(match?.trained);
    },
    encoderExists: (corpusId: number) => {
      const match = store.corpora.find((row) => row.id === corpusId);
      return Boolean(match?.trained);
    },
    touchCorpusAccess: async (corpusId: number, sessionId: string) => {
      store.touched.push({ corpusId, sessionId });
      return true;
    },
  };
}

function ownedStore(): {
  corpora: StoreCorpus[];
  pruned: number[];
  touched: Array<{ corpusId: number; sessionId: string }>;
} {
  return {
    pruned: [],
    touched: [],
    corpora: [
      {
        id: 1,
        session_id: "sess-owner",
        last_access: new Date(),
        documents: [{ id: 1, filename: "britannica.md", page_count: 99 }],
        trained: true,
      },
      {
        id: 12,
        session_id: "sess-owner",
        last_access: new Date(),
        documents: [
          { id: 21, filename: "notes.md", page_count: 4 },
          { id: 22, filename: "paper.pdf", page_count: 11 },
        ],
        trained: true,
      },
      {
        id: 44,
        session_id: "sess-other",
        last_access: new Date(),
        documents: [{ id: 90, filename: "secret.md", page_count: 8 }],
        trained: true,
      },
    ],
  };
}

afterEach(() => {
  setSessionCorpusDepsForTests(null);
});

describe("session cookie GET restores the owning corpus", () => {
  it("GET with a valid session cookie restores that corpus", async () => {
    const store = ownedStore();
    setSessionCorpusDepsForTests(fakeDeps(store));

    const response = await sessionGet(
      new Request("http://localhost/api/session", {
        headers: { cookie: `${SESSION_COOKIE}=sess-owner` },
      }),
    );
    assert.equal(response.status, 200);
    const payload = (await response.json()) as {
      hasSession: boolean;
      corpus: {
        corpusId: number;
        documents: Array<{ filename: string; pageCount: number }>;
        pageCount: number;
        trained: boolean;
        readyToAsk: boolean;
      } | null;
    };
    assert.equal(payload.hasSession, true);
    assert.ok(payload.corpus);
    assert.equal(payload.corpus?.corpusId, 12);
    assert.equal(payload.corpus?.pageCount, 15);
    assert.equal(payload.corpus?.trained, true);
    assert.equal(payload.corpus?.readyToAsk, true);
    assert.deepEqual(
      payload.corpus?.documents.map((doc) => doc.filename),
      ["notes.md", "paper.pdf"],
    );
    assert.deepEqual(store.touched, [{ corpusId: 12, sessionId: "sess-owner" }]);
    const setCookie = response.headers.get("set-cookie") || "";
    assert.match(setCookie, /corpusfit_corpus=12/);
  });

  it("missing cookie does not load someone else's corpus", async () => {
    const store = ownedStore();
    setSessionCorpusDepsForTests(fakeDeps(store));

    const response = await sessionGet(new Request("http://localhost/api/session"));
    const payload = (await response.json()) as {
      hasSession: boolean;
      corpus: unknown;
    };
    assert.equal(payload.hasSession, false);
    assert.equal(payload.corpus, null);
    assert.deepEqual(store.touched, []);
  });

  it("unknown cookie does not load someone else's corpus", async () => {
    const store = ownedStore();
    const state = await handleSessionGet(
      new Request("http://localhost/api/session", {
        headers: { cookie: `${SESSION_COOKIE}=sess-unknown` },
      }),
      fakeDeps(store),
    );
    assert.equal(state.hasSession, true);
    assert.equal(state.corpus, null);
    assert.deepEqual(store.touched, []);
  });

  it("never restores Britannica corpus #1 as the session collection", async () => {
    const store = ownedStore();
    store.corpora = store.corpora.filter((row) => row.id === 1);
    const state = await restoreSessionCorpus("sess-owner", fakeDeps(store));
    assert.equal(state.corpus, null);
  });
});
