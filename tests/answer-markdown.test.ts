import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import AnswerMarkdown, { safeAnswerLink } from "../app/components/AnswerMarkdown";

const render = (source: string) => renderToStaticMarkup(createElement(AnswerMarkdown, { source }));

describe("Markdown answers", () => {
  it("renders common Markdown formatting", () => {
    const html = render(
      "# Title\n\n**Bold** and *italic* with `code`.\nNext line.\n\n- one\n- two\n\n> quote\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n```\nx = 1\ny = 2\n```",
    );
    assert.match(html, /<h3>Title<\/h3>/);
    assert.match(html, /<strong>Bold<\/strong>/);
    assert.match(html, /<em>italic<\/em>/);
    assert.match(html, /<code>code<\/code>/);
    assert.match(html, /<br\/>\s*Next line\./);
    assert.match(html, /<li>one<\/li>/);
    assert.match(html, /<blockquote>/);
    assert.match(html, /<td>2<\/td>/);
    assert.match(html, /<pre><code>x = 1\ny = 2\n<\/code><\/pre>/);
  });

  it("shows raw HTML as text", () => {
    const html = render('<script>alert(1)</script>\n\nHi <img src=x onerror="alert(1)"> <b>there</b>');
    assert.doesNotMatch(html, /<script|<img|<b>/);
    assert.match(html, /&lt;script&gt;/);
  });

  it("keeps safe links and drops unsafe ones", () => {
    const html = render("[ok](https://example.com/a) and https://example.org");
    assert.match(html, /<a href="https:\/\/example\.com\/a" target="_blank" rel="noopener noreferrer nofollow">ok<\/a>/);
    assert.match(html, /href="https:\/\/example\.org\/"/);
    for (const url of ["javascript:alert(1)", "JAVASCRIPT:alert(1)", "data:text/html,hi", "vbscript:x", "file:///etc/passwd", "/relative", "//evil.test", "java&#x09;script:alert(1)"]) {
      const unsafe = render(`[click](${url})`);
      assert.doesNotMatch(unsafe, /<a /, url);
      assert.match(unsafe, /click/);
    }
    assert.equal(safeAnswerLink("mailto:a@example.com"), "mailto:a@example.com");
  });

  it("does not load images", () => {
    const html = render("![chart](https://example.com/x.png)");
    assert.doesNotMatch(html, /<img/);
    assert.match(html, /chart/);
  });

  it("preserves citation markers", () => {
    const html = render("Pressure rises [1] and falls [2][^3].\n\n[1]: barometer.md\n[2]: notes.md\n\n[^3]: Footnote source.");
    for (const marker of ["[1]", "[2]", "[^3]", "[1]: barometer.md", "[2]: notes.md", "[^3]: Footnote source."]) {
      assert.ok(html.includes(marker), `${marker} in ${html}`);
    }
    assert.doesNotMatch(html, /<a /);
  });
});
