import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { describe, it } from "node:test";
import {
  CrawlValidationError,
  DEFAULT_CRAWL_MAX_DEPTH,
  DEFAULT_CRAWL_MAX_PAGES,
  crawledPageToFile,
  summarizeSkippedUrls,
  validateCrawlRequest,
  validateCrawlUrl,
} from "../lib/crawl";
import { buildPythonCrawlPayload } from "../lib/python-service";
import { POST as crawlRoutePost } from "../app/api/crawl/route";

describe("crawl request validation and helpers", () => {
  it("validates http and https URLs and rejects unsupported schemes", () => {
    assert.equal(validateCrawlUrl("  https://example.com/docs  "), "https://example.com/docs");
    assert.throws(() => validateCrawlUrl(""), CrawlValidationError);
    assert.throws(() => validateCrawlUrl("not a url"), CrawlValidationError);
    assert.throws(() => validateCrawlUrl("javascript:alert(1)"), /Only http:\/\/ and https:\/\//);
    assert.throws(() => validateCrawlUrl("file:///etc/passwd"), /Only http:\/\/ and https:\/\//);
    assert.throws(() => validateCrawlUrl("ftp://example.com/a"), /Only http:\/\/ and https:\/\//);
  });

  it("normalizes crawl defaults, single-page mode, and bounds", () => {
    const defaults = validateCrawlRequest({ url: "https://example.com/start" });
    assert.deepEqual(defaults, {
      url: "https://example.com/start",
      crawlSameDomain: true,
      maxPages: DEFAULT_CRAWL_MAX_PAGES,
      maxDepth: DEFAULT_CRAWL_MAX_DEPTH,
      remainingPageBudget: 2500,
    });

    const single = validateCrawlRequest({
      url: "https://example.com/start",
      crawlSameDomain: false,
      maxPages: 12,
      maxDepth: 3,
      remainingPageBudget: 15,
    });
    assert.equal(single.crawlSameDomain, false);
    assert.equal(single.maxPages, 2500);
    assert.equal(single.maxDepth, 0);
    assert.equal(single.remainingPageBudget, 15);

    assert.throws(
      () => validateCrawlRequest({ url: "https://example.com/", maxPages: 0 }),
      /maxPages/,
    );
    assert.equal(
      validateCrawlRequest({ url: "https://example.com/", maxPages: 2500 }).maxPages,
      2500,
    );
    assert.throws(
      () => validateCrawlRequest({ url: "https://example.com/", maxPages: 2501 }),
      /maxPages/,
    );
    assert.equal(defaults.maxDepth, 2500);
    assert.throws(
      () => validateCrawlRequest({ url: "https://example.com/", maxDepth: 2501 }),
      /maxDepth/,
    );
    assert.throws(
      () => validateCrawlRequest({ url: "https://example.com/", remainingPageBudget: 0 }),
      /2500-page limit/,
    );
  });

  it("converts crawled pages into unique .md File objects and summarizes skipped URLs", async () => {
    const existing = new Set<string>(["example-com.md"]);
    const file = crawledPageToFile(
      {
        url: "https://example.com/",
        title: "Example",
        filename: "example-com.md",
        markdown: "# Example\n\nSource: https://example.com/\n\nBody text.\n",
        characters: 52,
        estimated_pages: 1,
        depth: 0,
        links_found: 2,
      },
      existing,
    );
    assert.equal(file.name, "example-com-2.md");
    assert.equal(file.type, "text/markdown");
    assert.match(await file.text(), /# Example/);

    assert.equal(
      summarizeSkippedUrls([
        { url: "https://other.com/a", reason: "off-domain" },
        { url: "https://other.com/b", reason: "off-domain" },
        { url: "https://example.com/x.png", reason: "non-html" },
        { url: "http://127.0.0.1/", reason: "ssrf-blocked: loopback" },
      ]),
      "2 off-domain, 1 non-html, 1 ssrf-blocked",
    );
  });

  it("serializes normalized crawl requests to Python snake_case payload", () => {
    const req = validateCrawlRequest({
      url: "https://example.com/docs",
      crawlSameDomain: true,
      maxPages: 8,
      maxDepth: 2,
      remainingPageBudget: 25,
    });
    assert.deepEqual(buildPythonCrawlPayload(req), {
      url: "https://example.com/docs",
      crawl_same_domain: true,
      max_pages: 8,
      max_depth: 2,
      remaining_page_budget: 25,
    });
  });
});

describe("/api/crawl route validation and proxying", () => {
  it("returns 400 for malformed JSON, invalid URL, or exhausted page budget", async () => {
    const badJson = await crawlRoutePost(
      new Request("http://localhost/api/crawl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{bad",
      }),
    );
    assert.equal(badJson.status, 400);

    const badScheme = await crawlRoutePost(
      new Request("http://localhost/api/crawl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: "file:///etc/hosts" }),
      }),
    );
    assert.equal(badScheme.status, 400);
    const badSchemePayload = (await badScheme.json()) as { error?: string };
    assert.match(badSchemePayload.error || "", /http:\/\/ and https:\/\//);

    const zeroBudget = await crawlRoutePost(
      new Request("http://localhost/api/crawl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: "https://example.com/", remainingPageBudget: 0 }),
      }),
    );
    assert.equal(zeroBudget.status, 400);
  });

  it("proxies valid crawl requests to the Python service and forwards errors", async () => {
    let receivedBody: Record<string, unknown> | null = null;
    let mode: "ok" | "ssrf" = "ok";

    const server = http.createServer((req, res) => {
      if (req.url !== "/crawl" || req.method !== "POST") {
        res.writeHead(404).end();
        return;
      }
      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(chunk));
      req.on("end", () => {
        receivedBody = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        if (mode === "ssrf") {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: "Blocked loopback address (127.0.0.1)." }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            seed_url: "https://example.com/",
            final_seed_url: "https://example.com/",
            domain: "example.com",
            engine: "playwright",
            fallback_reason: null,
            crawl_same_domain: true,
            max_pages: 6,
            max_depth: 2,
            remaining_page_budget: 40,
            total_estimated_pages: 1,
            links_discovered: 3,
            links_followed: 0,
            stopped_reason: "completed",
            elapsed_ms: 120,
            pages: [
              {
                url: "https://example.com/",
                title: "Example Domain",
                filename: "example-com.md",
                markdown: "# Example Domain\n\nSource: https://example.com/\n\nHello.\n",
                characters: 58,
                estimated_pages: 1,
                depth: 0,
                links_found: 3,
              },
            ],
            skipped: [],
            errors: [],
          }),
        );
      });
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    const prevPythonUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = `http://127.0.0.1:${port}`;

    try {
      const okRes = await crawlRoutePost(
        new Request("http://localhost/api/crawl", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: "https://example.com/",
            crawlSameDomain: true,
            maxPages: 6,
            remainingPageBudget: 40,
          }),
        }),
      );
      assert.equal(okRes.status, 200);
      assert.deepEqual(receivedBody, {
        url: "https://example.com/",
        crawl_same_domain: true,
        max_pages: 6,
        max_depth: 2500,
        remaining_page_budget: 40,
      });
      const okData = (await okRes.json()) as { engine?: string; pages?: unknown[] };
      assert.equal(okData.engine, "playwright");
      assert.equal(okData.pages?.length, 1);

      mode = "ssrf";
      const errRes = await crawlRoutePost(
        new Request("http://localhost/api/crawl", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: "http://127.0.0.1/" }),
        }),
      );
      assert.equal(errRes.status, 400);
      const errData = (await errRes.json()) as { error?: string };
      assert.match(errData.error || "", /loopback/i);
    } finally {
      server.close();
      if (prevPythonUrl === undefined) {
        delete process.env.PYTHON_SERVICE_URL;
      } else {
        process.env.PYTHON_SERVICE_URL = prevPythonUrl;
      }
    }
  });

  it("returns 503 when Python service is unreachable", async () => {
    const prevPythonUrl = process.env.PYTHON_SERVICE_URL;
    process.env.PYTHON_SERVICE_URL = "http://127.0.0.1:1";
    try {
      const res = await crawlRoutePost(
        new Request("http://localhost/api/crawl", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: "https://example.com/" }),
        }),
      );
      assert.equal(res.status, 503);
      const data = (await res.json()) as { error?: string };
      assert.match(data.error || "", /Python service is not reachable/i);
    } finally {
      if (prevPythonUrl === undefined) {
        delete process.env.PYTHON_SERVICE_URL;
      } else {
        process.env.PYTHON_SERVICE_URL = prevPythonUrl;
      }
    }
  });
});
