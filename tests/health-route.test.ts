import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { after, describe, it } from "node:test";
import { GET as getHealth } from "../app/api/health/route";
import { closePythonDispatchers } from "../lib/python-service";

after(async () => {
  await closePythonDispatchers();
});

describe("/api/health Voyage embedding status", () => {
  it("surfaces Voyage model, dimension, and project metadata without exposing secrets", async () => {
    const server = http.createServer((req, res) => {
      if (req.url === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            ok: true,
            embedding_dim: 1024,
            embedding_provider: "voyage",
            embedding_model: "voyage-4-large",
            voyage: {
              configured: true,
              model: "voyage-4-large",
              output_dimension: 1024,
              project_name: "CorpusFit",
              project_id: "proj_123",
            },
            qwen_reachable: false,
            qwen_chat_model: "qwen3:14b",
            database: { reachable: true, detail: "ok" },
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevUrl = process.env.PYTHON_SERVICE_URL;
    const prevDb = process.env.DATABASE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
    delete process.env.DATABASE_URL;

    try {
      const response = await getHealth();
      assert.equal(response.status, 200);
      const data = await response.json();
      assert.equal(data.python.reachable, true);
      assert.equal(data.python.embeddingProvider, "voyage");
      assert.equal(data.python.embeddingModel, "voyage-4-large");
      assert.equal(data.python.embeddingDim, 1024);
      assert.equal(data.python.voyage.configured, true);
      assert.equal(data.python.voyage.projectName, "CorpusFit");
      assert.equal(data.python.voyage.projectId, "proj_123");
      assert.equal(data.python.qwenReachable, false);
      assert.equal(data.python.qwenChatModel, "qwen3:14b");
    } finally {
      await closePythonDispatchers();
      server.close();
      if (prevUrl === undefined) {
        delete process.env.PYTHON_SERVICE_URL;
      } else {
        process.env.PYTHON_SERVICE_URL = prevUrl;
      }
      if (prevDb !== undefined) {
        process.env.DATABASE_URL = prevDb;
      }
    }
  });
});
