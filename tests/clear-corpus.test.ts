import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, beforeEach, describe, it } from "node:test";
import { DELETE as clearCorpus } from "../app/api/corpus/route";
import { POST as crawl } from "../app/api/crawl/route";
import { GET as pageUsage } from "../app/api/page-usage/route";
import { CLIENT_IP_HEADER, installPeerAddressCapture } from "../lib/client-ip";
import { PAGE_LIMIT, overAllowanceMessage, pageAllowance, toPageUsage } from "../lib/limits";
import { SESSION_HEADER } from "../lib/page-usage";
import { closePythonDispatchers } from "../lib/python-service";

async function listen(server: http.Server): Promise<number> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  return (server.address() as AddressInfo).port;
}

async function stampedHeaders(ip: string, session?: string): Promise<Headers> {
  const server = http.createServer((req, res) => res.end(JSON.stringify(req.headers)));
  const port = await listen(server);
  try {
    const response = await fetch(`http://127.0.0.1:${port}/`, { headers: { "x-real-ip": ip } });
    const headers = new Headers((await response.json()) as Record<string, string>);
    headers.delete("host");
    headers.delete("connection");
    if (session) {
      headers.set("cookie", `corpusfit_session=${session}`);
    }
    return headers;
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

describe("page allowance", () => {
  it("adds staged pages to consumed pages", () => {
    const files = [
      { pages: 100, trained: true },
      { pages: 40, trained: false },
    ];
    assert.deepEqual(pageAllowance(600, files), {
      used: 600,
      staged: 40,
      total: 640,
      remaining: PAGE_LIMIT - 600,
    });
    assert.equal(pageAllowance(0, files).used, 100);
    assert.equal(pageAllowance(50, [{ pages: 50, trained: false, restored: true }]).total, 50);
  });

  it("parses usage payloads and explains overruns", () => {
    assert.deepEqual(toPageUsage({ used: 10, limit: 2500, ttl_days: 14, corpus_ids: [7] }), {
      used: 10,
      limit: 2500,
      remaining: 2490,
      ttlDays: 14,
      corpusIds: [7],
    });
    assert.equal(toPageUsage({ error: "nope" }), null);
    assert.match(overAllowanceMessage(2490, 20), /only 10 of your 2500-page allowance/);
  });
});

describe("clear corpus and page usage routes", () => {
  let server: http.Server;
  let previousUrl: string | undefined;
  let seen: Array<{ url: string; headers: http.IncomingHttpHeaders; body: unknown }>;
  let reply: { status: number; body: unknown };

  before(async () => {
    installPeerAddressCapture();
    server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(chunk));
      req.on("end", () => {
        const raw = Buffer.concat(chunks).toString("utf8");
        seen.push({ url: req.url || "", headers: req.headers, body: raw ? JSON.parse(raw) : null });
        res.writeHead(reply.status, { "Content-Type": "application/json" });
        res.end(JSON.stringify(reply.body));
      });
    });
    const port = await listen(server);
    previousUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
  });

  beforeEach(() => {
    seen = [];
    reply = { status: 200, body: {} };
  });

  after(async () => {
    server.closeAllConnections();
    server.close();
    await closePythonDispatchers();
    if (previousUrl === undefined) {
      delete process.env.PYTHON_SERVICE_URL;
    } else {
      process.env.PYTHON_SERVICE_URL = previousUrl;
    }
  });

  async function clearRequest(corpusId: unknown, session?: string) {
    return new Request("http://localhost/api/corpus", {
      method: "DELETE",
      headers: await stampedHeaders("203.0.113.8", session),
      body: JSON.stringify({ corpusId }),
    });
  }

  it("refuses to clear Britannica, bad ids, and anonymous callers", async () => {
    assert.equal((await clearCorpus(await clearRequest(1, "sess-1"))).status, 403);
    assert.equal((await clearCorpus(await clearRequest("x", "sess-1"))).status, 400);
    assert.equal((await clearCorpus(await clearRequest(12))).status, 403);
    assert.equal(seen.length, 0);
  });

  it("clears with the caller's identity and returns remaining usage", async () => {
    reply.body = { ok: true, cleared: [12], usage: { used: 300, limit: 2500, corpus_ids: [] } };
    const response = await clearCorpus(await clearRequest(12, "sess-1"));
    assert.equal(response.status, 200);
    const payload = await response.json();
    assert.deepEqual(payload.cleared, [12]);
    assert.equal(payload.usage.remaining, 2200);
    assert.equal(seen[0].url, "/collections/clear");
    assert.deepEqual(seen[0].body, { session_id: "sess-1", corpus_id: 12 });
    assert.equal(seen[0].headers[CLIENT_IP_HEADER], "203.0.113.8");
    assert.match(response.headers.get("set-cookie") || "", /corpusfit_corpus=;/);
  });

  it("passes through a busy embedding job", async () => {
    reply = { status: 409, body: { detail: "An embedding job is running." } };
    const response = await clearCorpus(await clearRequest(12, "sess-1"));
    assert.equal(response.status, 409);
    assert.equal((await response.json()).error, "An embedding job is running.");
  });

  it("reads usage by session and network", async () => {
    reply.body = { ok: true, used: 500, limit: 2500, ttl_days: 14, corpus_ids: [] };
    const response = await pageUsage(
      new Request("http://localhost/api/page-usage", { headers: await stampedHeaders("203.0.113.8", "incognito") }),
    );
    assert.equal((await response.json()).remaining, 2000);
    assert.equal(seen[0].url, "/page-usage?session_id=incognito");
    assert.equal(seen[0].headers[CLIENT_IP_HEADER], "203.0.113.8");
  });

  it("sends the caller's identity with crawls", async () => {
    const response = await crawl(
      new Request("http://localhost/api/crawl", {
        method: "POST",
        headers: await stampedHeaders("203.0.113.8", "sess-1"),
        body: JSON.stringify({ url: "https://example.com/" }),
      }),
    );
    assert.equal(response.status, 200);
    assert.equal(seen[0].headers[SESSION_HEADER], "sess-1");
    assert.equal(seen[0].headers[CLIENT_IP_HEADER], "203.0.113.8");
  });
});
