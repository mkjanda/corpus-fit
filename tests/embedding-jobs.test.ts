import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { after, before, describe, it } from "node:test";
import * as incrementRoute from "../app/api/train/increment/route";
import * as trainRoute from "../app/api/train/route";
import {
  CLIENT_IP_HEADER,
  PEER_HEADER,
  clientIpFromRequest,
  installPeerAddressCapture,
  resolveClientIp,
} from "../lib/client-ip";
import { closePythonDispatchers } from "../lib/python-service";
import {
  EMBEDDING_JOB_BUSY_MESSAGE,
  abortOnPageHide,
  trainStartErrorMessage,
} from "../lib/train-stream";

async function listen(server: http.Server): Promise<number> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  return (server.address() as AddressInfo).port;
}

async function waitFor(predicate: () => boolean, timeoutMs = 3000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) {
      throw new Error("timed out waiting for condition");
    }
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

/** Run headers through a real Node server so the peer stamp is applied. */
async function stampedHeaders(headers: Record<string, string>): Promise<Headers> {
  const server = http.createServer((req, res) => {
    res.end(JSON.stringify(req.headers));
  });
  const port = await listen(server);
  try {
    const response = await fetch(`http://127.0.0.1:${port}/`, { headers });
    return new Headers((await response.json()) as Record<string, string>);
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

function trainRequest(path: string, headers: Headers, signal?: AbortSignal): Request {
  const form = new FormData();
  form.append("files", new File(["# Doc\n\nHello."], "doc.md", { type: "text/markdown" }));
  form.append("corpusId", "12");
  const init = new Headers(headers);
  init.delete("host");
  init.delete("connection");
  init.set("cookie", "corpusfit_session=sess-1");
  return new Request(`http://localhost${path}`, { method: "POST", body: form, headers: init, signal });
}

describe("client IP resolution", () => {
  before(() => installPeerAddressCapture());

  it("trusts forwarded headers only from the loopback proxy", () => {
    const headers = new Headers({ "x-real-ip": "203.0.113.4", "x-forwarded-for": "1.1.1.1, 203.0.113.5" });
    assert.equal(resolveClientIp("127.0.0.1", headers), "203.0.113.4");
    assert.equal(resolveClientIp("::1", headers), "203.0.113.4");
    assert.equal(resolveClientIp("198.51.100.8", headers), "198.51.100.8");
    assert.equal(
      resolveClientIp("127.0.0.1", new Headers({ "x-forwarded-for": "1.1.1.1, 203.0.113.5" })),
      "203.0.113.5",
    );
    assert.equal(resolveClientIp("127.0.0.1", new Headers({ "x-real-ip": "garbage" })), "127.0.0.1");
    assert.equal(resolveClientIp(undefined, headers), undefined);
  });

  it("uses the captured socket peer and rejects a forged peer stamp", async () => {
    const headers = await stampedHeaders({ "x-real-ip": "203.0.113.4", [PEER_HEADER]: "9.9.9.9;forged" });
    assert.equal(clientIpFromRequest(new Request("http://localhost/", { headers })), "203.0.113.4");
    const forged = new Request("http://localhost/", {
      headers: { [PEER_HEADER]: "127.0.0.1;forged", "x-real-ip": "203.0.113.4" },
    });
    assert.equal(clientIpFromRequest(forged), undefined);
  });
});

describe("training proxy", () => {
  let server: http.Server;
  let previousUrl: string | undefined;
  let seenIp: string | undefined;
  let closed = 0;
  let mode: "stream" | "busy" = "stream";

  before(async () => {
    installPeerAddressCapture();
    server = http.createServer((req, res) => {
      seenIp = req.headers[CLIENT_IP_HEADER] as string | undefined;
      req.resume();
      req.on("end", () => {
        if (mode === "busy") {
          res.writeHead(409, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: EMBEDDING_JOB_BUSY_MESSAGE }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/x-ndjson" });
        res.write(`${JSON.stringify({ type: "progress", percent: 10 })}\n`);
        res.on("close", () => {
          closed += 1;
        });
      });
    });
    const port = await listen(server);
    previousUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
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

  for (const [path, route] of [
    ["/api/train", trainRoute],
    ["/api/train/increment", incrementRoute],
  ] as const) {
    it(`${path} forwards the client IP and aborts upstream on disconnect`, async () => {
      mode = "stream";
      const headers = await stampedHeaders({ "x-real-ip": "203.0.113.4" });
      const client = new AbortController();
      const before = closed;
      const response = await route.POST(trainRequest(path, headers, client.signal));
      assert.equal(response.status, 200);
      assert.equal(seenIp, "203.0.113.4");
      const reader = response.body!.getReader();
      await reader.read();
      client.abort();
      await waitFor(() => closed === before + 1);
      await reader.cancel().catch(() => undefined);
    });

    it(`${path} aborts upstream when the response stream is cancelled`, async () => {
      mode = "stream";
      const before = closed;
      const response = await route.POST(trainRequest(path, new Headers()));
      assert.equal(seenIp, undefined);
      const reader = response.body!.getReader();
      await reader.read();
      await reader.cancel();
      await waitFor(() => closed === before + 1);
    });

    it(`${path} passes through the busy-job conflict`, async () => {
      mode = "busy";
      const response = await route.POST(trainRequest(path, new Headers()));
      assert.equal(response.status, 409);
      assert.deepEqual(await response.json(), { error: EMBEDDING_JOB_BUSY_MESSAGE });
    });
  }
});

describe("training UI helpers", () => {
  it("explains busy and rate-limited training starts", () => {
    assert.equal(trainStartErrorMessage(409, {}, "Training"), EMBEDDING_JOB_BUSY_MESSAGE);
    assert.equal(trainStartErrorMessage(409, { error: "busy" }, "Training"), "busy");
    assert.match(trainStartErrorMessage(429, {}, "Training"), /busy/);
    assert.equal(trainStartErrorMessage(500, {}, "Training"), "Training failed with HTTP 500.");
  });

  it("aborts the training request when the page is hidden", () => {
    const target = new EventTarget();
    const controller = new AbortController();
    const release = abortOnPageHide(controller, target);
    assert.equal(controller.signal.aborted, false);
    target.dispatchEvent(new Event("pagehide"));
    assert.equal(controller.signal.aborted, true);
    release();
  });
});
