"""Tests for webpage text extraction, same-domain crawling, and SSRF protection."""

from __future__ import annotations

import http.server
import socketserver
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from corpusfit.app import CrawlRequest, crawl_http  # noqa: E402
from corpusfit.crawl import (  # noqa: E402
    CRAWL_PAGE_LIMIT,
    DEFAULT_MAX_DEPTH,
    DEFAULT_TOTAL_TIMEOUT_S,
    MAX_TOTAL_TIMEOUT_S,
    CrawlError,
    SSRFError,
    crawl_site,
    crawl_timeout_for,
    extract_from_html,
    format_page_markdown,
    is_non_html_asset,
    is_same_domain,
    normalize_url,
    url_to_filename,
    validate_public_url,
)
from corpusfit.pages import CHARS_PER_PAGE, PAGE_LIMIT  # noqa: E402


def _playwright_chromium_available() -> bool:
    try:
        from corpusfit.crawl import _PlaywrightSession

        with _PlaywrightSession(url_validator=normalize_url):
            return True
    except Exception:
        return False


class _SiteFixture:
    """In-process HTTP server for deterministic crawl tests."""

    def __init__(self, routes: dict[str, tuple[int, dict[str, str], bytes]]) -> None:
        self._routes = routes
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "_SiteFixture":
        routes = self._routes

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                entry = routes.get(self.path)
                if entry is None:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"Not Found")
                    return
                status, headers, body = entry
                self.send_response(status)
                for key, val in headers.items():
                    self.send_header(key, val)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        class ReuseTCPServer(socketserver.TCPServer):
            allow_reuse_address = True

        self._server = ReuseTCPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)


class UrlAndDomainTests(unittest.TestCase):
    def test_normalize_url_lowercases_strips_fragment_and_default_port(self) -> None:
        self.assertEqual(
            normalize_url("HTTPS://Example.COM:443/docs/../guide/#section-2"),
            "https://example.com/guide/",
        )
        self.assertEqual(
            normalize_url("http://EXAMPLE.com:80"),
            "http://example.com/",
        )
        self.assertEqual(
            normalize_url("http://example.com:8080/page?a=1#top"),
            "http://example.com:8080/page?a=1",
        )

    def test_same_domain_exact_host_matching(self) -> None:
        seed = "https://docs.example.com/start"
        self.assertTrue(is_same_domain("https://docs.example.com/next", seed))
        self.assertTrue(is_same_domain("http://DOCS.EXAMPLE.COM/other", seed))
        self.assertFalse(is_same_domain("https://example.com/other", seed))
        self.assertFalse(is_same_domain("https://blog.docs.example.com/post", seed))
        self.assertFalse(is_same_domain("https://evil.com/docs.example.com", seed))
        self.assertFalse(is_same_domain("https://docs.example.com:8443/next", seed))

    def test_non_html_asset_detection(self) -> None:
        self.assertTrue(is_non_html_asset("https://example.com/logo.png"))
        self.assertTrue(is_non_html_asset("https://example.com/app.js?v=123"))
        self.assertTrue(is_non_html_asset("https://example.com/site.css"))
        self.assertTrue(is_non_html_asset("https://example.com/archive.tar.gz"))
        self.assertTrue(is_non_html_asset("https://example.com/video.mp4"))
        self.assertFalse(is_non_html_asset("https://example.com/guide"))
        self.assertFalse(is_non_html_asset("https://example.com/docs/v1.2/"))
        self.assertFalse(is_non_html_asset("https://example.com/page.html"))

    def test_url_to_filename_deduplicates_cleanly(self) -> None:
        used: set[str] = set()
        first = url_to_filename("https://example.com/docs/intro", used)
        second = url_to_filename("https://example.com/docs/intro", used)
        self.assertEqual(first, "example-com-docs-intro.md")
        self.assertEqual(second, "example-com-docs-intro-2.md")


class SSRFProtectionTests(unittest.TestCase):
    def test_rejects_non_http_schemes(self) -> None:
        for bad in ("file:///etc/passwd", "ftp://example.com/a", "javascript:alert(1)", "data:text/html,hi"):
            with self.assertRaises(SSRFError):
                validate_public_url(bad)

    def test_rejects_loopback_private_link_local_multicast_reserved_ips(self) -> None:
        blocked = [
            "http://127.0.0.1/",
            "http://127.0.0.5:8000/admin",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://10.0.0.1/",
            "http://172.16.5.4/",
            "http://192.168.1.10/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
            "http://240.0.0.1/",
            "http://localhost:3000/",
            "http://api.internal/secret",
        ]
        for url in blocked:
            with self.subTest(url=url):
                with self.assertRaises(SSRFError):
                    validate_public_url(url)

    def test_rejects_hostname_resolving_to_private_or_loopback_ip(self) -> None:
        with self.assertRaises(SSRFError):
            validate_public_url(
                "https://rebind.example.com/",
                dns_resolver=lambda _host, _port: ["93.184.216.34", "127.0.0.1"],
            )
        with self.assertRaises(SSRFError):
            validate_public_url(
                "https://meta.example.com/",
                dns_resolver=lambda _host, _port: ["169.254.169.254"],
            )

    def test_allows_public_ip_resolution(self) -> None:
        normalized = validate_public_url(
            "https://Example.COM/docs#intro",
            dns_resolver=lambda _host, _port: ["93.184.216.34"],
        )
        self.assertEqual(normalized, "https://example.com/docs")

    def test_rejects_redirect_to_loopback_in_fallback_engine(self) -> None:
        with _SiteFixture(
            {
                "/": (
                    302,
                    {"Location": "http://127.0.0.1:9999/secret"},
                    b"",
                )
            }
        ) as site:
            def seed_ok_redirect_checked(candidate: str) -> str:
                norm = normalize_url(candidate)
                if norm == f"{site.base_url}/":
                    return norm
                return validate_public_url(norm)

            with self.assertRaises(SSRFError):
                crawl_site(
                    f"{site.base_url}/",
                    engine="html-fallback",
                    url_validator=seed_ok_redirect_checked,
                )


class HtmlFallbackExtractionTests(unittest.TestCase):
    def test_strips_scripts_styles_svg_hidden_and_resolves_links(self) -> None:
        html = """
        <!doctype html>
        <html>
          <head>
            <title>CorpusFit Docs</title>
            <style>body { color: red; }</style>
            <script>const secret = "should_not_appear";</script>
          </head>
          <body>
            <h1>Autoencoder Guide</h1>
            <p>Visible paragraph with <a href="/guide/part-2#top">Part 2</a>.</p>
            <div style="display: none">Hidden inline text</div>
            <p hidden>Hidden attribute text</p>
            <span aria-hidden="true">Hidden aria text</span>
            <noscript>Enable JavaScript</noscript>
            <svg><text>SVG icon text</text></svg>
            <ul>
              <li>First point</li>
              <li>Second point</li>
            </ul>
            <a href="https://external.example.org/out">External</a>
          </body>
        </html>
        """
        title, body_md, links = extract_from_html(html, "https://docs.example.com/guide/start")
        self.assertEqual(title, "CorpusFit Docs")
        self.assertIn("# Autoencoder Guide", body_md)
        self.assertIn("Visible paragraph with Part 2.", body_md)
        self.assertIn("- First point", body_md)
        self.assertIn("- Second point", body_md)
        for forbidden in (
            "should_not_appear",
            "color: red",
            "Hidden inline text",
            "Hidden attribute text",
            "Hidden aria text",
            "Enable JavaScript",
            "SVG icon text",
        ):
            self.assertNotIn(forbidden, body_md)

        self.assertIn("https://docs.example.com/guide/part-2#top", links)
        self.assertIn("https://external.example.org/out", links)

        formatted = format_page_markdown(title, "https://docs.example.com/guide/start", body_md)
        self.assertTrue(formatted.startswith("# CorpusFit Docs\n\nSource: https://docs.example.com/guide/start"))


class CrawlBehaviorTests(unittest.TestCase):
    def test_bfs_same_domain_crawl_fallback_and_filtering(self) -> None:
        routes = {
            "/": (
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"""<html><head><title>Home</title></head><body>
                <h1>Home Page</h1>
                <p>Welcome to the test corpus.</p>
                <a href="/about#bio">About</a>
                <a href="/about#team">About Dup</a>
                <a href="/logo.png">Logo</a>
                <a href="https://other.example.org/ext">External</a>
                </body></html>""",
            ),
            "/about": (
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"""<html><head><title>About</title></head><body>
                <h1>About Us</h1>
                <p>Detailed background.</p>
                <a href="/deep">Deep Page</a>
                <a href="/">Back Home</a>
                </body></html>""",
            ),
            "/deep": (
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"""<html><head><title>Deep</title></head><body>
                <p>Depth two page content.</p>
                </body></html>""",
            ),
        }
        with _SiteFixture(routes) as site:
            result = crawl_site(
                f"{site.base_url}/",
                crawl_same_domain=True,
                max_pages=10,
                max_depth=2,
                remaining_page_budget=50,
                engine="html-fallback",
                url_validator=normalize_url,
            )

        self.assertEqual(result.engine, "html-fallback")
        self.assertEqual(len(result.pages), 3)
        urls = [p.url for p in result.pages]
        self.assertEqual(
            urls,
            [f"{site.base_url}/", f"{site.base_url}/about", f"{site.base_url}/deep"],
        )
        self.assertEqual(result.links_followed, 2)
        skip_reasons = {item.reason for item in result.skipped}
        self.assertIn("off-domain", skip_reasons)
        self.assertIn("non-html", skip_reasons)

    def test_single_page_mode_does_not_follow_links(self) -> None:
        routes = {
            "/": (
                200,
                {"Content-Type": "text/html"},
                b'<html><head><title>Only</title></head><body><a href="/child">Child</a><p>Body</p></body></html>',
            ),
            "/child": (
                200,
                {"Content-Type": "text/html"},
                b"<html><head><title>Child</title></head><body><p>Should not be fetched</p></body></html>",
            ),
        }
        with _SiteFixture(routes) as site:
            result = crawl_site(
                f"{site.base_url}/",
                crawl_same_domain=False,
                max_pages=10,
                engine="html-fallback",
                url_validator=normalize_url,
            )
        self.assertEqual(len(result.pages), 1)
        self.assertEqual(result.links_followed, 0)

    def test_stops_when_remaining_page_budget_is_exhausted(self) -> None:
        long_text = ("CorpusFit manifold research notes. " * 200).encode("utf-8")
        # Each page exceeds CHARS_PER_PAGE (~7000 chars -> 3 estimated pages).
        self.assertGreater(len(long_text), CHARS_PER_PAGE * 2)
        routes = {
            "/": (
                200,
                {"Content-Type": "text/html"},
                b'<html><head><title>P1</title></head><body><p>'
                + long_text
                + b'</p><a href="/p2">P2</a><a href="/p3">P3</a></body></html>',
            ),
            "/p2": (
                200,
                {"Content-Type": "text/html"},
                b"<html><head><title>P2</title></head><body><p>"
                + long_text
                + b"</p></body></html>",
            ),
            "/p3": (
                200,
                {"Content-Type": "text/html"},
                b"<html><head><title>P3</title></head><body><p>"
                + long_text
                + b"</p></body></html>",
            ),
        }
        with _SiteFixture(routes) as site:
            result = crawl_site(
                f"{site.base_url}/",
                crawl_same_domain=True,
                max_pages=10,
                remaining_page_budget=4,
                engine="html-fallback",
                url_validator=normalize_url,
            )
        self.assertEqual(len(result.pages), 1)
        self.assertLessEqual(result.total_estimated_pages, 4)
        self.assertEqual(result.stopped_reason, "page_budget")
        self.assertTrue(any(item.reason.startswith("page_budget:") for item in result.skipped))

    def test_auto_engine_falls_back_cleanly_when_playwright_unavailable(self) -> None:
        routes = {
            "/": (
                200,
                {"Content-Type": "text/html"},
                b"<html><head><title>Fallback</title></head><body><p>Static content</p></body></html>",
            )
        }
        with _SiteFixture(routes) as site:
            with patch(
                "corpusfit.crawl._PlaywrightSession.__enter__",
                side_effect=RuntimeError("Chromium missing"),
            ):
                result = crawl_site(
                    f"{site.base_url}/",
                    crawl_same_domain=False,
                    engine="auto",
                    url_validator=normalize_url,
                )
        self.assertEqual(result.engine, "html-fallback")
        self.assertIn("Chromium missing", result.fallback_reason or "")
        self.assertEqual(len(result.pages), 1)
        self.assertIn("Static content", result.pages[0].markdown)

    @unittest.skipUnless(
        _playwright_chromium_available(),
        "Playwright Chromium is not available in this environment",
    )
    def test_playwright_renders_js_dom_text_and_discovers_dynamic_links(self) -> None:
        routes = {
            "/": (
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"""<!doctype html>
                <html>
                  <head>
                    <title>SPA Home</title>
                    <style>.secret { display: none; }</style>
                  </head>
                  <body>
                    <div id="root">Loading...</div>
                    <div class="secret">CSS hidden text</div>
                    <svg><text>SVG noise</text></svg>
                    <script>
                      const root = document.getElementById("root");
                      root.innerHTML =
                        "<h1>Rendered Heading</h1>" +
                        "<p>Dynamically hydrated paragraph from JS.</p>" +
                        '<a href="/hydrated-subpage#frag">Next JS Link</a>' +
                        '<a href="https://offdomain.example.org/skip">External</a>';
                    </script>
                  </body>
                </html>""",
            ),
            "/hydrated-subpage": (
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"""<!doctype html>
                <html>
                  <head><title>Hydrated Subpage</title></head>
                  <body>
                    <main id="app"></main>
                    <script>
                      document.getElementById("app").innerHTML =
                        "<h2>Subpage Section</h2><p>Second page rendered by Chromium.</p>";
                    </script>
                  </body>
                </html>""",
            ),
        }
        with _SiteFixture(routes) as site:
            result = crawl_site(
                f"{site.base_url}/",
                crawl_same_domain=True,
                max_pages=5,
                max_depth=2,
                engine="playwright",
                url_validator=normalize_url,
            )

        self.assertEqual(result.engine, "playwright")
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(len(result.pages), 2)
        home_md = result.pages[0].markdown
        self.assertIn("# SPA Home", home_md)
        self.assertIn("# Rendered Heading", home_md)
        self.assertIn("Dynamically hydrated paragraph from JS.", home_md)
        self.assertNotIn("CSS hidden text", home_md)
        self.assertNotIn("SVG noise", home_md)
        self.assertIn("Second page rendered by Chromium.", result.pages[1].markdown)
        self.assertEqual(result.links_followed, 1)
        self.assertTrue(any(item.reason == "off-domain" for item in result.skipped))

    def test_http_endpoint_enforces_production_ssrf(self) -> None:
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            crawl_http(CrawlRequest(url="http://127.0.0.1:8000/health"))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("loopback", str(ctx.exception.detail).lower())

    def _fake_crawl(self, body_chars: int, **kwargs):
        def fetch(url: str, **_ignored):
            index = int(url.rstrip("/").rsplit("/", 1)[-1])
            return url, f"Page {index}", "x" * body_chars, [f"https://example.com/{index + 1}"]

        with patch("corpusfit.crawl._fetch_html_fallback", side_effect=fetch):
            return crawl_site(
                "https://example.com/0",
                engine="html-fallback",
                url_validator=normalize_url,
                **kwargs,
            )

    def test_max_pages_counts_text_pages(self) -> None:
        # Each web page is about three text pages.
        result = self._fake_crawl(CHARS_PER_PAGE * 2 + 100, max_pages=10)
        self.assertEqual(len(result.pages), 3)
        self.assertEqual(result.total_estimated_pages, 9)
        self.assertEqual(result.stopped_reason, "max_pages")
        self.assertTrue(result.skipped[-1].reason.startswith("max_pages:"))

    def test_full_text_page_limit_is_reachable_on_a_link_chain(self) -> None:
        result = self._fake_crawl(10, max_pages=CRAWL_PAGE_LIMIT)
        self.assertEqual(result.total_estimated_pages, 2500)
        self.assertEqual(len(result.pages), 2500)
        self.assertEqual(result.pages[-1].depth, 2499)
        self.assertEqual(result.stopped_reason, "max_pages")
        self.assertEqual(result.remaining_page_budget, PAGE_LIMIT)

    def test_single_page_mode_keeps_multi_text_page_document(self) -> None:
        result = self._fake_crawl(CHARS_PER_PAGE * 3, crawl_same_domain=False, max_pages=1)
        self.assertEqual(len(result.pages), 1)
        self.assertEqual(result.total_estimated_pages, 4)

    def test_crawl_request_bounds_and_scaled_timeout(self) -> None:
        request = CrawlRequest(url="https://example.com/", max_pages=2500)
        self.assertEqual(request.max_depth, 2500)
        self.assertEqual(DEFAULT_MAX_DEPTH, CRAWL_PAGE_LIMIT)
        self.assertIsNone(request.total_timeout_s)
        self.assertEqual(request.remaining_page_budget, 2500)
        with self.assertRaises(ValidationError):
            CrawlRequest(url="https://example.com/", max_pages=2501)
        with self.assertRaises(ValidationError):
            CrawlRequest(url="https://example.com/", max_depth=2501)
        self.assertEqual(crawl_timeout_for(10), DEFAULT_TOTAL_TIMEOUT_S)
        self.assertEqual(crawl_timeout_for(100), 300.0)
        self.assertEqual(crawl_timeout_for(2500), MAX_TOTAL_TIMEOUT_S)
        self.assertEqual(MAX_TOTAL_TIMEOUT_S, 7500.0)

    def test_zero_budget_raises_crawl_error(self) -> None:
        with self.assertRaises(CrawlError):
            crawl_site(
                "https://example.com/",
                remaining_page_budget=0,
                url_validator=normalize_url,
            )


if __name__ == "__main__":
    unittest.main()
