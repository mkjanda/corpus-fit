import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { after, describe, it } from "node:test";
import { GET as getHealth } from "../app/api/health/route";
import { formatAskAnswer } from "../lib/ask-answer";
import {
  CLAUDE_MODEL,
  ClaudeModelError,
  checkClaudeModel,
  claudeModelLabel,
  toClaudeHealth,
} from "../lib/claude-models";
import { closePythonDispatchers } from "../lib/python-service";

after(async () => {
  await closePythonDispatchers();
});

describe("locked Claude model", () => {
  it("matches the Python model", () => {
    const source = readFileSync(
      path.join(__dirname, "../services/python/corpusfit/claude_chat.py"),
      "utf8",
    );
    assert.equal(CLAUDE_MODEL, "claude-sonnet-5-6");
    assert.match(source, new RegExp(`^CLAUDE_MODEL = "${CLAUDE_MODEL}"$`, "m"));
    assert.equal(claudeModelLabel(CLAUDE_MODEL), "Claude Sonnet 5.6");
  });

  it("accepts only Claude Sonnet 5.6 from a client", () => {
    for (const ok of [undefined, null, "", "claude-sonnet-5-6", " claude-sonnet-5-6 "]) {
      assert.doesNotThrow(() => checkClaudeModel(ok));
    }
    for (const bad of [
      "claude-opus-5-6",
      "claude-haiku-5-5",
      "claude-fable-5-2",
      "claude-unknown",
      "toString",
      5,
      { id: "claude-sonnet-5-6" },
    ]) {
      assert.throws(() => checkClaudeModel(bad), ClaudeModelError);
    }
  });

  it("reports the locked model in health", () => {
    assert.deepEqual(toClaudeHealth({ configured: true }), {
      configured: true,
      model: "claude-sonnet-5-6",
    });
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
      assert.equal(data.python.claude.model, "claude-sonnet-5-6");
      assert.equal(data.python.claude.models, undefined);
      assert.equal(data.python.chatProvider, "claude");
      assert.equal(data.python.chatModel, "claude-sonnet-5-6");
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
