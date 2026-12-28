import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import { DELETE as collectionDelete, POST as collectionPost } from "../app/api/collection/route";
import { GET as quotaGet } from "../app/api/quota/route";
import { basePath, normalizeBasePath, withBasePath } from "../lib/base-path";
import { sessionCookieOptions } from "../lib/session";

const original = process.env.NEXT_PUBLIC_BASE_PATH;

function setBasePath(value: string | undefined) {
  if (value === undefined) {
    delete process.env.NEXT_PUBLIC_BASE_PATH;
  } else {
    process.env.NEXT_PUBLIC_BASE_PATH = value;
  }
}

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      return sourceFiles(full);
    }
    return /\.(tsx?|css)$/.test(entry.name) ? [full] : [];
  });
}

describe("base path", () => {
  beforeEach(() => setBasePath(undefined));
  afterEach(() => setBasePath(original));

  it("leaves paths unchanged when NEXT_PUBLIC_BASE_PATH is unset", () => {
    assert.equal(basePath(), "");
    assert.equal(withBasePath("/api/health"), "/api/health");
    assert.equal(sessionCookieOptions().path, "/");
  });

  it("prefixes app paths and scopes cookies when NEXT_PUBLIC_BASE_PATH is set", () => {
    setBasePath("/corpusfit");
    assert.equal(basePath(), "/corpusfit");
    assert.equal(withBasePath("/api/train/increment"), "/corpusfit/api/train/increment");
    assert.equal(withBasePath("icon.svg"), "/corpusfit/icon.svg");
    assert.equal(sessionCookieOptions().path, "/corpusfit");
  });

  it("normalizes slashes and whitespace", () => {
    assert.equal(normalizeBasePath(undefined), "");
    assert.equal(normalizeBasePath(""), "");
    assert.equal(normalizeBasePath("/"), "");
    assert.equal(normalizeBasePath(" corpusfit/ "), "/corpusfit");
    assert.equal(normalizeBasePath("/apps/corpusfit/"), "/apps/corpusfit");
  });

  for (const [value, expected] of [
    [undefined, "/"],
    ["/corpusfit", "/corpusfit"],
  ] as const) {
    it(`sets and clears route cookies with Path=${expected}`, async () => {
      setBasePath(value);
      const responses = [
        await quotaGet(),
        await collectionPost(
          new Request("http://localhost/api/collection", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ corpusId: 7 }),
          }),
        ),
        await collectionDelete(),
      ];
      for (const response of responses) {
        const cookie = response.headers.get("set-cookie") || "";
        assert.equal(cookie.match(/Path=([^;]*)/)?.[1], expected);
      }
    });
  }

  it("routes every client fetch and root-relative asset through withBasePath", () => {
    const files = sourceFiles(path.join(__dirname, "..", "app"));
    let wrapped = 0;
    for (const file of files) {
      const source = readFileSync(file, "utf8");
      assert.doesNotMatch(source, /\bfetch\(\s*["'`]\//, `${file} has an unprefixed fetch`);
      assert.doesNotMatch(source, /\b(href|src|action)=\{?["'`]\/(?!\/)/, `${file} has an unprefixed asset`);
      assert.doesNotMatch(source, /url\(\s*["']?\/(?!\/)/, `${file} has an unprefixed CSS asset`);
      wrapped += source.match(/\bfetch\(\s*withBasePath\(/g)?.length ?? 0;
    }
    assert.ok(wrapped >= 11);
  });
});
