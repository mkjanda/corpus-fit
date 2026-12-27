import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { after, describe, it } from "node:test";
import {
  DEFAULT_PYTHON_TIMEOUT_MS,
  buildCollectionFormData,
  closePythonDispatchers,
  createPythonDispatcher,
  pythonFetch,
  pythonServiceTimeoutMs,
} from "../lib/python-service";
import * as askRoute from "../app/api/ask/route";
import * as crawlRoute from "../app/api/crawl/route";
import * as incrementRoute from "../app/api/train/increment/route";
import * as trainRoute from "../app/api/train/route";

after(async () => {
  await closePythonDispatchers();
});

describe("python service timeout configuration", () => {
  it("defaults to unlimited (0 ms) and parses PYTHON_SERVICE_TIMEOUT_MS safely", () => {
    assert.equal(DEFAULT_PYTHON_TIMEOUT_MS, 0);
    assert.equal(pythonServiceTimeoutMs(undefined), 0);
    assert.equal(pythonServiceTimeoutMs(""), 0);
    assert.equal(pythonServiceTimeoutMs("   "), 0);
    assert.equal(pythonServiceTimeoutMs("0"), 0);
    assert.equal(pythonServiceTimeoutMs("600000"), 600_000);
    assert.equal(pythonServiceTimeoutMs(" 3600000.9 "), 3_600_000);
    assert.equal(pythonServiceTimeoutMs("-5"), 0);
    assert.equal(pythonServiceTimeoutMs("not-a-number"), 0);
  });

  it("creates an undici Agent dispatcher for configured timeouts", async () => {
    const agent = createPythonDispatcher({ timeoutMs: 0, connectTimeoutMs: 5000 });
    assert.equal(agent.closed, false);
    await agent.close();
    assert.equal(agent.closed, true);
  });

  it("does not enforce short maxDuration caps on long-running API routes", () => {
    assert.equal(trainRoute.runtime, "nodejs");
    assert.equal(incrementRoute.runtime, "nodejs");
    assert.equal(crawlRoute.runtime, "nodejs");
    assert.equal(askRoute.runtime, "nodejs");
    assert.equal((trainRoute as { maxDuration?: number }).maxDuration, undefined);
    assert.equal((incrementRoute as { maxDuration?: number }).maxDuration, undefined);
    assert.equal((crawlRoute as { maxDuration?: number }).maxDuration, undefined);
    assert.equal((askRoute as { maxDuration?: number }).maxDuration, undefined);
  });
});

describe("pythonFetch undici streaming and FormData handling", () => {
  it("avoids UND_ERR_BODY_TIMEOUT on paused streams when timeout is 0 and enforces finite timeouts", async () => {
    const server = http.createServer((req, res) => {
      if (req.url === "/slow-stream") {
        res.writeHead(200, { "Content-Type": "application/x-ndjson" });
        res.write(`${JSON.stringify({ type: "progress", percent: 10 })}\n`);
        setTimeout(() => {
          res.end(`${JSON.stringify({ type: "done", percent: 100 })}\n`);
        }, 1400);
        return;
      }
      if (req.url === "/slow-headers") {
        setTimeout(() => {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: true }));
        }, 1400);
        return;
      }
      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevUrl = process.env.PYTHON_SERVICE_URL;
    const prevTimeout = process.env.PYTHON_SERVICE_TIMEOUT_MS;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
    delete process.env.PYTHON_SERVICE_TIMEOUT_MS;

    try {
      // With a short finite bodyTimeout, undici reproduces UND_ERR_BODY_TIMEOUT.
      await assert.rejects(
        async () => {
          const response = await pythonFetch("/slow-stream", {
            method: "POST",
            body: JSON.stringify({}),
            timeoutMs: 200,
          });
          await response.text();
        },
        (error: unknown) => {
          const err = error as { cause?: { code?: string }; code?: string };
          return (err.cause?.code || err.code) === "UND_ERR_BODY_TIMEOUT";
        },
      );

      // With default unlimited timeout (0), the exact same paused stream completes cleanly.
      const unlimitedStream = await pythonFetch("/slow-stream", {
        method: "POST",
        body: JSON.stringify({}),
      });
      assert.equal(unlimitedStream.status, 200);
      const lines = (await unlimitedStream.text()).trim().split("\n");
      assert.equal(lines.length, 2);
      assert.equal(JSON.parse(lines[1]).type, "done");

      // With default unlimited timeout (0), delayed headers also complete cleanly.
      const unlimitedHeaders = await pythonFetch("/slow-headers", {
        method: "POST",
        body: JSON.stringify({}),
      });
      assert.equal(unlimitedHeaders.status, 200);
      assert.deepEqual(await unlimitedHeaders.json(), { ok: true });
    } finally {
      await closePythonDispatchers();
      server.close();
      if (prevUrl === undefined) {
        delete process.env.PYTHON_SERVICE_URL;
      } else {
        process.env.PYTHON_SERVICE_URL = prevUrl;
      }
      if (prevTimeout === undefined) {
        delete process.env.PYTHON_SERVICE_TIMEOUT_MS;
      } else {
        process.env.PYTHON_SERVICE_TIMEOUT_MS = prevTimeout;
      }
    }
  });

  it("serializes global FormData uploads as multipart/form-data with files intact", async () => {
    let seenContentType = "";
    let seenBody = "";

    const server = http.createServer((req, res) => {
      seenContentType = String(req.headers["content-type"] || "");
      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(chunk));
      req.on("end", () => {
        seenBody = Buffer.concat(chunks).toString("utf8");
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true }));
      });
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;

    try {
      const form = buildCollectionFormData({
        sessionId: "sess-upload",
        files: [new File(["hello corpusfit"], "notes.md", { type: "text/markdown" })],
        documentTypes: ["analytical"],
      });
      const response = await pythonFetch("/collections/build", {
        method: "POST",
        body: form,
      });
      assert.equal(response.status, 200);
      assert.match(seenContentType, /^multipart\/form-data; boundary=/);
      assert.match(seenBody, /name="session_id"[\s\S]*sess-upload/);
      assert.match(seenBody, /filename="notes\.md"/);
      assert.match(seenBody, /hello corpusfit/);
      assert.match(seenBody, /\["analytical"\]/);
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
