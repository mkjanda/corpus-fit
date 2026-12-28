import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { after, describe, it } from "node:test";
import { GET as getHealth } from "../app/api/health/route";
import { formatAskAnswer } from "../lib/ask-answer";
import {
  CLAUDE_MODELS,
  ClaudeModelError,
  DEFAULT_CLAUDE_MODEL,
  parseClaudeModel,
  toClaudeHealth,
} from "../lib/claude-models";
import { closePythonDispatchers } from "../lib/python-service";

after(async () => {
  await closePythonDispatchers();
});

describe("Claude model selection", () => {
  it("matches the Python allowlist and default", () => {
    const source = readFileSync(
      path.join(__dirname, "../services/python/corpusfit/claude_chat.py"),
      "utf8",
    );
    const block = source.match(/CLAUDE_MODELS: dict\[str, str\] = \{([^}]*)\}/)?.[1] ?? "";
    const pythonModels = [...block.matchAll(/"([^"]+)": "([^"]+)"/g)].map(([, id, label]) => ({
      id,
      label,
    }));
    assert.deepEqual(pythonModels, CLAUDE_MODELS.map((model) => ({ ...model })));
    assert.match(source, new RegExp(`DEFAULT_CLAUDE_MODEL = "${DEFAULT_CLAUDE_MODEL}"`));
    assert.equal(DEFAULT_CLAUDE_MODEL, "claude-sonnet-5-6");
  });

  it("accepts known models and rejects anything else", () => {
    assert.equal(parseClaudeModel(undefined), null);
    assert.equal(parseClaudeModel(null), null);
    assert.equal(parseClaudeModel(""), null);
    assert.equal(parseClaudeModel("claude-opus-5-6"), "claude-opus-5-6");
    for (const bad of ["claude-unknown", "toString", 5, { id: "claude-opus-5-6" }]) {
      assert.throws(() => parseClaudeModel(bad), ClaudeModelError);
    }
  });

  it("keeps an invalid configured model unset", () => {
    const health = toClaudeHealth({ configured: true, model: null, error: "bad CLAUDE_MODEL" });
    assert.equal(health.model, null);
    assert.equal(health.error, "bad CLAUDE_MODEL");
  });

  it("names Claude in the passage fallback", () => {
    const answer = formatAskAnswer({
      question: "What?",
      hits: [{ chunk_id: 1, similarity_256: 0.8, similarity_1500: 0.9, body: "Passage." }],
      stub: false,
      rewriteProvider: "claude",
      rewriteFallback: "Claude HTTP 401",
    });
    assert.match(answer, /Claude answer was unavailable \(Claude HTTP 401\)/);
    assert.doesNotMatch(answer, /Qwen/);
  });

  it("surfaces Claude status from /api/health without extra fields", async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          qwen_reachable: false,
          qwen_chat_model: "qwen3:14b",
          claude: {
            configured: true,
            model: "claude-opus-5-6",
            error: null,
            api_key: "should-not-leak",
          },
          database: { reachable: true, detail: "ok" },
        }),
      );
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevUrl = process.env.PYTHON_SERVICE_URL;
    const prevDb = process.env.DATABASE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;
    delete process.env.DATABASE_URL;
    try {
      const data = await (await getHealth()).json();
      assert.equal(data.python.claude.configured, true);
      assert.equal(data.python.claude.model, "claude-opus-5-6");
      assert.equal(data.python.claude.models.length, CLAUDE_MODELS.length);
      assert.equal(data.python.chatProvider, "claude");
      assert.equal(data.python.chatModel, "claude-opus-5-6");
      assert.doesNotMatch(JSON.stringify(data), /should-not-leak/);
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
