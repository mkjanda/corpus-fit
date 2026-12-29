"""Webpage text extraction and same-domain BFS crawling for CorpusFit.

Uses headless Playwright Chromium when installed to render JavaScript and
extract readable Markdown plus ``<a href>`` links from the live DOM. When
Playwright or Chromium is unavailable, falls back cleanly to an HTTP + HTML
parser engine and reports which engine ran.

All seed URLs, crawled links, and HTTP/browser redirects are validated against
SSRF rules (``http``/``https`` only; DNS resolved and rejected for loopback,
private, link-local, multicast, unspecified, CGNAT, and reserved addresses).
"""

from __future__ import annotations

import ipaddress
import os
import posixpath
import re
import shutil
import socket
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Callable, Literal
from urllib.parse import urljoin, urlsplit, urlunsplit

from corpusfit.pages import CHARS_PER_PAGE, PAGE_LIMIT, estimate_pages_from_text

CrawlEngine = Literal["playwright", "html-fallback"]
RequestedEngine = Literal["auto", "playwright", "html-fallback"]

# Crawl limits count text pages (CHARS_PER_PAGE characters each, at least one
# per web page), the same unit as the collection PAGE_LIMIT.
CRAWL_PAGE_LIMIT = 2500
DEFAULT_MAX_PAGES = 10
# Deep enough that a linear chain of one-page links can still fill the limit.
MAX_DEPTH = CRAWL_PAGE_LIMIT
DEFAULT_MAX_DEPTH = MAX_DEPTH
DEFAULT_PAGE_TIMEOUT_S = 15.0
DEFAULT_TOTAL_TIMEOUT_S = 45.0
TIMEOUT_PER_TEXT_PAGE_S = 3.0
MAX_TOTAL_TIMEOUT_S = CRAWL_PAGE_LIMIT * TIMEOUT_PER_TEXT_PAGE_S
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 5 * 1024 * 1024
USER_AGENT = "CorpusFitCrawler/1.0 (+https://github.com/mkjanda/corpus-fit)"

_NON_HTML_EXTENSIONS = frozenset(
    {
        # Images
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".bmp",
        ".tif", ".tiff", ".avif", ".heic", ".heif",
        # Audio & video
        ".mp3", ".mp4", ".m4a", ".m4v", ".wav", ".ogg", ".ogv", ".oga",
        ".webm", ".avi", ".mov", ".mkv", ".flac", ".aac", ".wmv",
        # Archives & binaries
        ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
        ".exe", ".dmg", ".pkg", ".deb", ".rpm", ".iso", ".bin", ".wasm",
        ".apk", ".msi",
        # Styles, scripts, fonts, source maps
        ".css", ".js", ".mjs", ".cjs", ".map", ".woff", ".woff2", ".ttf",
        ".otf", ".eot",
        # Non-HTML documents & feeds
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv",
        ".xml", ".rss", ".atom", ".json", ".yaml", ".yml",
    }
)

_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
)

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_WS_INLINE = re.compile(r"[ \t\r\f\v]+")
_MULTI_BLANK = re.compile(r"\n{3,}")
_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b",
    re.IGNORECASE,
)
_SLUG_INVALID = re.compile(r"[^a-z0-9]+")


class CrawlError(ValueError):
    """Raised when a crawl request is invalid or the seed URL fails."""


class SSRFError(CrawlError):
    """Raised when a URL targets a disallowed scheme or non-public network."""


class OffDomainRedirectError(CrawlError):
    """Raised when a crawled child link redirects to another host."""


@dataclass(frozen=True)
class CrawledPage:
    url: str
    title: str
    filename: str
    markdown: str
    characters: int
    estimated_pages: int
    depth: int
    links_found: int

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "filename": self.filename,
            "markdown": self.markdown,
            "characters": self.characters,
            "estimated_pages": self.estimated_pages,
            "depth": self.depth,
            "links_found": self.links_found,
        }


@dataclass(frozen=True)
class SkippedUrl:
    url: str
    reason: str

    def to_dict(self) -> dict:
        return {"url": self.url, "reason": self.reason}


@dataclass(frozen=True)
class CrawlUrlError:
    url: str
    error: str

    def to_dict(self) -> dict:
        return {"url": self.url, "error": self.error}


@dataclass(frozen=True)
class CrawlResult:
    seed_url: str
    final_seed_url: str
    domain: str
    engine: CrawlEngine
    fallback_reason: str | None
    crawl_same_domain: bool
    max_pages: int
    max_depth: int
    remaining_page_budget: int
    total_estimated_pages: int
    links_discovered: int
    links_followed: int
    stopped_reason: str
    elapsed_ms: int
    pages: list[CrawledPage] = field(default_factory=list)
    skipped: list[SkippedUrl] = field(default_factory=list)
    errors: list[CrawlUrlError] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "seed_url": self.seed_url,
            "final_seed_url": self.final_seed_url,
            "domain": self.domain,
            "engine": self.engine,
            "fallback_reason": self.fallback_reason,
            "crawl_same_domain": self.crawl_same_domain,
            "max_pages": self.max_pages,
            "max_depth": self.max_depth,
            "remaining_page_budget": self.remaining_page_budget,
            "total_estimated_pages": self.total_estimated_pages,
            "links_discovered": self.links_discovered,
            "links_followed": self.links_followed,
            "stopped_reason": self.stopped_reason,
            "elapsed_ms": self.elapsed_ms,
            "pages": [page.to_dict() for page in self.pages],
            "skipped": [item.to_dict() for item in self.skipped],
            "errors": [item.to_dict() for item in self.errors],
        }


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _effective_port(scheme: str, port: int | None) -> int:
    return port if port is not None else _default_port(scheme)


def normalize_url(raw_url: str) -> str:
    """Normalize an HTTP/HTTPS URL for deduplication and crawling.

    Lowercases scheme and hostname, removes default ports, strips fragments,
    and resolves dot segments in the path.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise CrawlError("A URL is required.")
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SSRFError(
            f"Unsupported URL scheme '{parsed.scheme or '(none)'}'. Only http:// and https:// URLs are allowed."
        )
    if not parsed.hostname:
        raise CrawlError("URL must include a hostname.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise CrawlError(f"Invalid URL port in {cleaned!r}.") from exc

    hostname = parsed.hostname.lower().rstrip(".")
    if not hostname:
        raise CrawlError("URL must include a hostname.")

    host_display = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and port != _default_port(scheme):
        netloc = f"{host_display}:{port}"
    else:
        netloc = host_display

    raw_path = parsed.path or "/"
    had_trailing_slash = raw_path.endswith("/") and raw_path != "/"
    norm_path = posixpath.normpath(raw_path)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    if had_trailing_slash and not norm_path.endswith("/"):
        norm_path += "/"

    return urlunsplit((scheme, netloc, norm_path, parsed.query, ""))


def is_same_domain(candidate_url: str, seed_url: str) -> bool:
    """Return True only when ``candidate_url`` shares the exact host as ``seed_url``.

    Exact host matching rejects different domains and different subdomains.
    When either URL uses a non-default port, ports must also match.
    """
    try:
        cand = urlsplit(normalize_url(candidate_url))
        seed = urlsplit(normalize_url(seed_url))
    except CrawlError:
        return False

    if (cand.hostname or "").lower() != (seed.hostname or "").lower():
        return False

    cand_default = cand.port is None or cand.port == _default_port(cand.scheme)
    seed_default = seed.port is None or seed.port == _default_port(seed.scheme)
    if not cand_default or not seed_default:
        return _effective_port(cand.scheme, cand.port) == _effective_port(
            seed.scheme, seed.port
        )
    return True


def is_non_html_asset(url: str) -> bool:
    """Return True if the URL path clearly points to a non-HTML asset."""
    path = urlsplit(url).path.lower()
    if not path or path.endswith("/"):
        return False
    segment = path.rsplit("/", 1)[-1]
    if "." not in segment:
        return False
    ext = "." + segment.rsplit(".", 1)[-1]
    return ext in _NON_HTML_EXTENSIONS


def _check_ip_address(ip_str: str) -> None:
    try:
        raw_ip = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise SSRFError(f"Blocked invalid IP address: {ip_str}") from exc

    ip = raw_ip.ipv4_mapped if isinstance(raw_ip, ipaddress.IPv6Address) and raw_ip.ipv4_mapped else raw_ip

    if ip.is_loopback:
        raise SSRFError(f"Blocked loopback address ({ip}).")
    if ip.is_link_local:
        raise SSRFError(f"Blocked link-local address ({ip}).")
    if ip.is_multicast:
        raise SSRFError(f"Blocked multicast address ({ip}).")
    if ip.is_unspecified:
        raise SSRFError(f"Blocked unspecified address ({ip}).")
    if ip.is_reserved:
        raise SSRFError(f"Blocked reserved address ({ip}).")
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
        raise SSRFError(f"Blocked carrier-grade NAT address ({ip}).")
    if ip.is_private or not ip.is_global:
        raise SSRFError(f"Blocked private or non-public address ({ip}).")


def _default_dns_resolver(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        addr = sockaddr[0]
        if addr not in ips:
            ips.append(addr)
    return ips


def validate_public_url(
    raw_url: str,
    *,
    dns_resolver: Callable[[str, int], list[str]] | None = None,
) -> str:
    """Validate that a URL is public HTTP/HTTPS and passes SSRF IP checks."""
    normalized = normalize_url(raw_url)
    parsed = urlsplit(normalized)
    hostname = (parsed.hostname or "").lower()
    port = _effective_port(parsed.scheme, parsed.port)

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise SSRFError(f"Blocked local hostname '{hostname}'.")

    # Direct IP literal check first.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        resolver = dns_resolver or _default_dns_resolver
        try:
            resolved_ips = resolver(hostname, port)
        except socket.gaierror as exc:
            raise CrawlError(f"Could not resolve hostname '{hostname}': {exc}") from exc
        if not resolved_ips:
            raise CrawlError(f"DNS returned no addresses for '{hostname}'.")
        for ip_str in resolved_ips:
            _check_ip_address(ip_str)
    else:
        _check_ip_address(hostname)

    return normalized


def url_to_filename(url: str, existing: set[str] | None = None) -> str:
    """Generate a clean, unique ``.md`` filename derived from a URL."""
    parsed = urlsplit(url)
    host = _SLUG_INVALID.sub("-", (parsed.hostname or "page").lower()).strip("-")
    path_slug = _SLUG_INVALID.sub("-", parsed.path.lower()).strip("-")
    query_slug = _SLUG_INVALID.sub("-", parsed.query.lower()).strip("-")

    parts = [part for part in (host, path_slug, query_slug[:24] if query_slug else "") if part]
    stem = "-".join(parts) if parts else "webpage"
    if len(stem) > 76:
        stem = stem[:76].rstrip("-")
    candidate = f"{stem}.md"
    if existing is None:
        return candidate

    if candidate not in existing:
        existing.add(candidate)
        return candidate

    index = 2
    while True:
        numbered = f"{stem}-{index}.md"
        if numbered not in existing:
            existing.add(numbered)
            return numbered
        index += 1


def format_page_markdown(title: str, url: str, body_markdown: str) -> str:
    """Build a staged CorpusFit Markdown document with title and source URL header."""
    clean_title = _WS_INLINE.sub(" ", (title or "").strip()) or url
    body = _normalize_markdown_text(body_markdown)

    # Avoid duplicating an identical leading H1 if the body already opens with it.
    first_line = body.splitlines()[0].strip() if body else ""
    if first_line.lower() == f"# {clean_title.lower()}":
        rest = "\n".join(body.splitlines()[1:]).strip()
        body = rest

    parts = [f"# {clean_title}", f"Source: {url}"]
    if body:
        parts.append(body)
    return "\n\n".join(parts).strip() + "\n"


def _normalize_markdown_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    joined = "\n".join(lines).strip()
    return _MULTI_BLANK.sub("\n\n", joined)


def _is_hidden_attrs(attrs: dict[str, str | None]) -> bool:
    if "hidden" in attrs:
        return True
    aria_hidden = (attrs.get("aria-hidden") or "").strip().lower()
    if aria_hidden == "true":
        return True
    style = attrs.get("style") or ""
    if style and _HIDDEN_STYLE_RE.search(style):
        return True
    return False


class _FallbackHTMLParser(HTMLParser):
    """Extract clean readable Markdown, title, and resolved ``<a href>`` links."""

    _IGNORE_TAGS = frozenset(
        {"script", "style", "noscript", "svg", "template", "iframe", "object", "embed", "canvas"}
    )
    _VOID_TAGS = frozenset(
        {
            "area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr",
        }
    )
    _HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
    _BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "tr", "dt", "dd"}
    )

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title_parts: list[str] = []
        self.links: list[str] = []
        self._blocks: list[str] = []
        self._current: list[str] = []
        self._in_title = False
        self._in_pre = False
        self._list_stack: list[tuple[str, int]] = []
        self._heading_level: int | None = None
        self._in_blockquote = False
        self._skip_depth = 0
        self._skip_stack: list[tuple[str, bool]] = []
        self._table_row_cells: list[str] | None = None

    def _flush_current(self) -> None:
        raw = "".join(self._current)
        self._current = []
        if self._in_pre:
            cleaned = raw.strip("\n")
            if cleaned.strip():
                self._blocks.append(f"```\n{cleaned}\n```")
            return
        text = _WS_INLINE.sub(" ", raw).strip()
        if not text:
            return
        if self._table_row_cells is not None:
            self._table_row_cells.append(text)
            return
        if self._heading_level is not None:
            self._blocks.append(f"{'#' * self._heading_level} {text}")
            return
        if self._in_blockquote:
            self._blocks.append(f"> {text}")
            return
        self._blocks.append(text)

    def handle_startendtag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): v for k, v in attrs_list}
        if tag == "base" and attrs.get("href"):
            self.base_url = urljoin(self.base_url, attrs["href"] or "")
        elif tag == "br" and self._skip_depth == 0:
            self._current.append("\n")

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): v for k, v in attrs_list}

        if tag == "base" and attrs.get("href"):
            self.base_url = urljoin(self.base_url, attrs["href"] or "")

        if tag in self._VOID_TAGS:
            if tag == "br" and self._skip_depth == 0:
                self._current.append("\n")
            return

        if tag == "title" and self._skip_depth == 0:
            self._in_title = True

        # Extract <a href> from non-skipped content (matches live DOM querySelectorAll('a[href]')).
        if tag == "a" and attrs.get("href") and self._skip_depth == 0:
            href = (attrs.get("href") or "").strip()
            if href:
                resolved = urljoin(self.base_url, href)
                self.links.append(resolved)

        should_skip = tag in self._IGNORE_TAGS or _is_hidden_attrs(attrs)
        self._skip_stack.append((tag, should_skip))
        if should_skip:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if tag in self._HEADING_TAGS:
            self._flush_current()
            self._heading_level = self._HEADING_TAGS[tag]
        elif tag == "pre":
            self._flush_current()
            self._in_pre = True
        elif tag == "blockquote":
            self._flush_current()
            self._in_blockquote = True
        elif tag in {"ul", "ol"}:
            self._flush_current()
            self._list_stack.append((tag, 0))
        elif tag == "li":
            self._flush_current()
            if self._list_stack:
                list_kind, count = self._list_stack[-1]
                count += 1
                self._list_stack[-1] = (list_kind, count)
                prefix = f"{count}. " if list_kind == "ol" else "- "
                self._current.append(prefix)
            else:
                self._current.append("- ")
        elif tag == "tr":
            self._flush_current()
            self._table_row_cells = []
        elif tag in {"td", "th"}:
            self._flush_current()
        elif tag in self._BLOCK_TAGS:
            self._flush_current()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._VOID_TAGS:
            return
        if tag == "title":
            self._in_title = False

        # Unwind matching open tag on the stack so malformed HTML doesn't jam _skip_depth.
        for idx in range(len(self._skip_stack) - 1, -1, -1):
            if self._skip_stack[idx][0] == tag:
                popped = self._skip_stack[idx:]
                del self._skip_stack[idx:]
                for _t, was_skip in popped:
                    if was_skip and self._skip_depth > 0:
                        self._skip_depth -= 1
                break

        if self._skip_depth > 0:
            return

        if tag in self._HEADING_TAGS:
            self._flush_current()
            self._heading_level = None
        elif tag == "pre":
            self._flush_current()
            self._in_pre = False
        elif tag == "blockquote":
            self._flush_current()
            self._in_blockquote = False
        elif tag in {"ul", "ol"}:
            self._flush_current()
            if self._list_stack:
                self._list_stack.pop()
        elif tag == "li":
            self._flush_current()
        elif tag in {"td", "th"}:
            self._flush_current()
        elif tag == "tr":
            self._flush_current()
            if self._table_row_cells:
                cells = [cell for cell in self._table_row_cells if cell]
                if cells:
                    self._blocks.append("| " + " | ".join(cells) + " |")
            self._table_row_cells = None
        elif tag in self._BLOCK_TAGS:
            self._flush_current()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self._current.append(data)
        else:
            self._current.append(data)

    def result(self) -> tuple[str, str, list[str]]:
        self._flush_current()
        title = _WS_INLINE.sub(" ", "".join(self.title_parts)).strip()
        # Keep adjacent list items grouped cleanly.
        rendered: list[str] = []
        prev_was_list = False
        for block in self._blocks:
            is_list = bool(re.match(r"^(?:- |\d+\. )", block))
            if rendered:
                rendered.append("\n" if (is_list and prev_was_list) else "\n\n")
            rendered.append(block)
            prev_was_list = is_list
        return title, _normalize_markdown_text("".join(rendered)), self.links


def extract_from_html(html: str, base_url: str) -> tuple[str, str, list[str]]:
    """Parse static HTML into ``(title, body_markdown, resolved_links)``."""
    parser = _FallbackHTMLParser(base_url)
    parser.feed(html)
    parser.close()
    return parser.result()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch_html_fallback(
    url: str,
    *,
    timeout_s: float,
    url_validator: Callable[[str], str],
    allowed_seed_url: str | None = None,
) -> tuple[str, str, str, list[str]]:
    """Fetch one page via urllib with per-hop SSRF validation and parse HTML.

    Returns ``(final_url, title, body_markdown, resolved_links)``.
    """
    opener = urllib.request.build_opener(_NoRedirectHandler())
    current_url = url_validator(url)

    for _hop in range(MAX_REDIRECTS + 1):
        req = urllib.request.Request(
            current_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
            },
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                content_type = (resp.headers.get("Content-Type") or "").lower()
                raw_bytes = resp.read(MAX_HTML_BYTES + 1)
                if len(raw_bytes) > MAX_HTML_BYTES:
                    raw_bytes = raw_bytes[:MAX_HTML_BYTES]
                charset = resp.headers.get_content_charset() or "utf-8"
        except urllib.error.HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308}:
                location = exc.headers.get("Location")
                if not location:
                    raise CrawlError(f"Redirect HTTP {exc.code} without Location header.") from exc
                next_url = urljoin(current_url, location)
                validated_next = url_validator(next_url)
                if allowed_seed_url is not None and not is_same_domain(
                    validated_next, allowed_seed_url
                ):
                    raise OffDomainRedirectError(f"Redirected off-domain to {validated_next}")
                current_url = validated_next
                continue
            raise CrawlError(f"HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise CrawlError(f"Request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise CrawlError("Page request timed out.") from exc

        if status >= 400:
            raise CrawlError(f"HTTP {status}")
        if content_type and not any(ct in content_type for ct in _ALLOWED_CONTENT_TYPES):
            raise CrawlError(f"Skipped non-HTML content-type '{content_type.split(';')[0]}'")

        text = raw_bytes.decode(charset, errors="replace")
        if "text/plain" in content_type or "text/markdown" in content_type:
            return current_url, "", _normalize_markdown_text(text), []
        title, body_md, links = extract_from_html(text, current_url)
        return current_url, title, body_md, links

    raise CrawlError(f"Exceeded maximum redirects ({MAX_REDIRECTS}).")


_PLAYWRIGHT_EXTRACT_JS = r"""
() => {
  const SKIP_TAGS = new Set([
    "SCRIPT", "STYLE", "NOSCRIPT", "SVG", "TEMPLATE",
    "IFRAME", "OBJECT", "EMBED", "CANVAS"
  ]);

  function isHidden(el) {
    if (!el || el.nodeType !== 1) return false;
    if (el.hasAttribute("hidden")) return true;
    if ((el.getAttribute("aria-hidden") || "").toLowerCase() === "true") return true;
    try {
      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden") return true;
    } catch (_) {}
    return false;
  }

  // Extract all <a href> links from the live rendered DOM, resolved against window.location.href.
  const links = [];
  const seenLinks = new Set();
  for (const anchor of document.querySelectorAll("a[href]")) {
    const rawHref = (anchor.getAttribute("href") || "").trim();
    if (!rawHref) continue;
    try {
      const resolved = new URL(rawHref, window.location.href).href;
      if (!seenLinks.has(resolved)) {
        seenLinks.add(resolved);
        links.push(resolved);
      }
    } catch (_) {}
  }

  const blocks = [];
  let inlineBuf = [];

  function flushInline() {
    const text = inlineBuf.join("").replace(/[ \t\r\f\v]+/g, " ").trim();
    inlineBuf = [];
    if (text) blocks.push(text);
  }

  function inlineText(node) {
    if (!node) return "";
    if (node.nodeType === 3) return node.nodeValue || "";
    if (node.nodeType !== 1) return "";
    const tag = (node.tagName || "").toUpperCase();
    if (SKIP_TAGS.has(tag) || isHidden(node)) return "";
    if (tag === "BR") return "\n";
    let out = "";
    for (const child of node.childNodes) {
      out += inlineText(child);
    }
    return out;
  }

  function walk(node) {
    if (!node) return;
    if (node.nodeType === 3) {
      inlineBuf.push(node.nodeValue || "");
      return;
    }
    if (node.nodeType !== 1) return;
    const tag = (node.tagName || "").toUpperCase();
    if (SKIP_TAGS.has(tag) || isHidden(node)) return;

    if (/^H[1-6]$/.test(tag)) {
      flushInline();
      const level = Number(tag.slice(1));
      const text = inlineText(node).replace(/\s+/g, " ").trim();
      if (text) blocks.push("#".repeat(level) + " " + text);
      return;
    }

    if (tag === "PRE") {
      flushInline();
      const code = (node.innerText || node.textContent || "").trim();
      if (code) blocks.push("```\n" + code + "\n```");
      return;
    }

    if (tag === "BLOCKQUOTE") {
      flushInline();
      const text = inlineText(node).replace(/\s+/g, " ").trim();
      if (text) blocks.push("> " + text);
      return;
    }

    if (tag === "UL" || tag === "OL") {
      flushInline();
      let idx = 0;
      const items = [];
      for (const child of node.children) {
        if (child.tagName !== "LI" || isHidden(child)) continue;
        idx += 1;
        const text = inlineText(child).replace(/\s+/g, " ").trim();
        if (text) {
          items.push((tag === "OL" ? `${idx}. ` : "- ") + text);
        }
      }
      if (items.length > 0) blocks.push(items.join("\n"));
      return;
    }

    if (tag === "TABLE") {
      flushInline();
      const rows = [];
      for (const tr of node.querySelectorAll("tr")) {
        if (isHidden(tr)) continue;
        const cells = [];
        for (const cell of tr.children) {
          if ((cell.tagName === "TD" || cell.tagName === "TH") && !isHidden(cell)) {
            const text = inlineText(cell).replace(/\s+/g, " ").trim();
            if (text) cells.push(text);
          }
        }
        if (cells.length > 0) rows.push("| " + cells.join(" | ") + " |");
      }
      if (rows.length > 0) blocks.push(rows.join("\n"));
      return;
    }

    if (tag === "BR") {
      inlineBuf.push("\n");
      return;
    }

    const BLOCK_TAGS = new Set([
      "P", "DIV", "SECTION", "ARTICLE", "MAIN", "HEADER", "FOOTER", "ASIDE", "NAV", "DL", "DT", "DD", "LI"
    ]);
    if (BLOCK_TAGS.has(tag)) {
      flushInline();
      for (const child of node.childNodes) {
        walk(child);
      }
      flushInline();
      return;
    }

    for (const child of node.childNodes) {
      walk(child);
    }
  }

  if (document.body) {
    walk(document.body);
    flushInline();
  }

  return {
    title: (document.title || "").trim(),
    markdown: blocks.join("\n\n"),
    links,
    finalUrl: window.location.href,
  };
}
"""


def _find_system_chromium() -> str | None:
    env_bin = os.environ.get("CORPUSFIT_CHROMIUM_EXECUTABLE", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for candidate in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
    ):
        found = shutil.which(candidate)
        if found:
            return found
    return None


class _PlaywrightSession:
    """Context manager wrapping a headless Playwright Chromium browser."""

    def __init__(self, *, url_validator: Callable[[str], str]) -> None:
        self._url_validator = url_validator
        self._pw_cm = None
        self._pw = None
        self._browser = None
        self._context = None

    def __enter__(self) -> "_PlaywrightSession":
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError("playwright is not installed") from exc

        self._pw_cm = sync_playwright()
        self._pw = self._pw_cm.__enter__()

        launch_args = ["--no-sandbox", "--disable-dev-shm-usage"]
        launch_errors: list[str] = []
        try:
            self._browser = self._pw.chromium.launch(headless=True, args=launch_args)
        except Exception as exc:
            launch_errors.append(str(exc))
            fallback_bin = _find_system_chromium()
            if fallback_bin:
                try:
                    self._browser = self._pw.chromium.launch(
                        headless=True,
                        executable_path=fallback_bin,
                        args=launch_args,
                    )
                except Exception as exc2:
                    launch_errors.append(str(exc2))
            if self._browser is None:
                self._cleanup()
                raise RuntimeError(
                    f"Chromium failed to launch ({'; '.join(launch_errors)}). "
                    "Run `playwright install chromium`."
                ) from exc

        self._context = self._browser.new_context(
            user_agent=USER_AGENT,
            ignore_https_errors=False,
        )
        return self

    def _cleanup(self) -> None:
        for obj, method in (
            (self._context, "close"),
            (self._browser, "close"),
        ):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        if self._pw_cm is not None:
            try:
                self._pw_cm.__exit__(None, None, None)
            except Exception:
                pass
        self._context = None
        self._browser = None
        self._pw = None
        self._pw_cm = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._cleanup()

    def fetch(
        self,
        url: str,
        *,
        timeout_s: float,
        allowed_seed_url: str | None = None,
    ) -> tuple[str, str, str, list[str]]:
        assert self._context is not None
        validated_target = self._url_validator(url)
        page = self._context.new_page()
        blocked_reason: list[str] = []

        def handle_route(route) -> None:
            req = route.request
            req_url = req.url
            if req_url.startswith(("about:", "data:", "blob:")):
                route.continue_()
                return
            try:
                self._url_validator(req_url)
            except CrawlError as exc:
                if req.is_navigation_request() and req.frame == page.main_frame:
                    blocked_reason.append(str(exc))
                route.abort("blockedbyclient")
                return
            if req.resource_type in {"image", "media", "font"}:
                route.abort()
                return
            route.continue_()

        try:
            page.route("**/*", handle_route)
            timeout_ms = max(1000, int(timeout_s * 1000))
            response = page.goto(
                validated_target,
                wait_until="domcontentloaded",
                timeout=timeout_ms,
            )
            if blocked_reason:
                raise SSRFError(blocked_reason[0])
            if response is not None:
                if response.status >= 400:
                    raise CrawlError(f"HTTP {response.status}")
                content_type = (response.headers.get("content-type") or "").lower()
                if content_type and not any(
                    ct in content_type for ct in _ALLOWED_CONTENT_TYPES
                ):
                    raise CrawlError(
                        f"Skipped non-HTML content-type '{content_type.split(';')[0]}'"
                    )

            # Give client-side JS frameworks a brief window to finish rendering.
            try:
                page.wait_for_load_state("networkidle", timeout=min(3000, timeout_ms))
            except Exception:
                pass

            extracted = page.evaluate(_PLAYWRIGHT_EXTRACT_JS)
            final_url_raw = extracted.get("finalUrl") or page.url or validated_target
            final_url = self._url_validator(final_url_raw)
            if allowed_seed_url is not None and not is_same_domain(
                final_url, allowed_seed_url
            ):
                raise OffDomainRedirectError(f"Redirected off-domain to {final_url}")

            title = str(extracted.get("title") or "").strip()
            body_md = _normalize_markdown_text(str(extracted.get("markdown") or ""))
            links = [str(item) for item in (extracted.get("links") or []) if item]
            return final_url, title, body_md, links
        except CrawlError:
            raise
        except Exception as exc:
            if blocked_reason:
                raise SSRFError(blocked_reason[0]) from exc
            raise CrawlError(f"Browser navigation failed: {exc}") from exc
        finally:
            try:
                page.close()
            except Exception:
                pass


def crawl_timeout_for(text_pages: int) -> float:
    """Return a total crawl timeout sized for ``text_pages`` of text."""
    scaled = max(0, int(text_pages)) * TIMEOUT_PER_TEXT_PAGE_S
    return min(MAX_TOTAL_TIMEOUT_S, max(DEFAULT_TOTAL_TIMEOUT_S, scaled))


def crawl_site(
    url: str,
    *,
    crawl_same_domain: bool = True,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    remaining_page_budget: int = PAGE_LIMIT,
    page_timeout_s: float = DEFAULT_PAGE_TIMEOUT_S,
    total_timeout_s: float | None = None,
    engine: RequestedEngine = "auto",
    url_validator: Callable[[str], str] | None = None,
) -> CrawlResult:
    """Fetch a seed URL and optionally BFS-crawl same-domain links.

    ``max_pages`` and ``remaining_page_budget`` count estimated text pages. The
    number of web pages fetched is not capped separately. When
    ``total_timeout_s`` is omitted it scales with the text pages requested.

    ``url_validator`` is an internal test hook; production callers always use
    ``validate_public_url`` which enforces full DNS + IP SSRF checks.
    """
    validator = url_validator or validate_public_url
    started = time.perf_counter()

    if remaining_page_budget < 1:
        raise CrawlError(
            f"No page budget remaining ({PAGE_LIMIT}-page collection limit reached)."
        )

    effective_max_pages = (
        max(1, min(int(max_pages), CRAWL_PAGE_LIMIT)) if crawl_same_domain else CRAWL_PAGE_LIMIT
    )
    effective_max_depth = max(0, min(int(max_depth), MAX_DEPTH)) if crawl_same_domain else 0
    effective_budget = min(int(remaining_page_budget), PAGE_LIMIT)
    if effective_budget < effective_max_pages:
        text_page_cap, cap_reason = effective_budget, "page_budget"
    else:
        text_page_cap, cap_reason = effective_max_pages, "max_pages"
    per_page_timeout = max(1.0, min(float(page_timeout_s), 30.0))
    if total_timeout_s is None:
        total_timeout_s = (
            crawl_timeout_for(text_page_cap) if crawl_same_domain else DEFAULT_TOTAL_TIMEOUT_S
        )
    overall_timeout = max(per_page_timeout, min(float(total_timeout_s), MAX_TOTAL_TIMEOUT_S))

    seed_url = validator(url)
    if is_non_html_asset(seed_url):
        raise CrawlError("Seed URL points to a non-HTML asset rather than a webpage.")

    chosen_engine: CrawlEngine = "html-fallback"
    fallback_reason: str | None = None
    pw_session: _PlaywrightSession | None = None

    if engine in {"auto", "playwright"}:
        try:
            pw_session = _PlaywrightSession(url_validator=validator)
            pw_session.__enter__()
            chosen_engine = "playwright"
        except Exception as exc:
            pw_session = None
            if engine == "playwright":
                raise CrawlError(f"Playwright engine unavailable: {exc}") from exc
            chosen_engine = "html-fallback"
            fallback_reason = str(exc)

    pages: list[CrawledPage] = []
    skipped: list[SkippedUrl] = []
    errors: list[CrawlUrlError] = []
    used_filenames: set[str] = set()
    visited: set[str] = set()
    queued: set[str] = {seed_url}
    queue: deque[tuple[str, int]] = deque([(seed_url, 0)])

    canonical_seed_url = seed_url
    budget_used = 0
    links_discovered = 0
    links_followed = 0
    stopped_reason = "completed"

    try:
        while queue:
            elapsed = time.perf_counter() - started
            if elapsed >= overall_timeout:
                stopped_reason = "timeout"
                break
            if budget_used >= text_page_cap:
                stopped_reason = cap_reason
                break

            current_url, depth = queue.popleft()
            if current_url in visited:
                continue
            visited.add(current_url)

            remaining_time = max(1.0, overall_timeout - (time.perf_counter() - started))
            step_timeout = min(per_page_timeout, remaining_time)
            is_seed = depth == 0 and len(pages) == 0

            try:
                if pw_session is not None:
                    final_url, title, body_md, raw_links = pw_session.fetch(
                        current_url,
                        timeout_s=step_timeout,
                        allowed_seed_url=None if is_seed else canonical_seed_url,
                    )
                else:
                    final_url, title, body_md, raw_links = _fetch_html_fallback(
                        current_url,
                        timeout_s=step_timeout,
                        url_validator=validator,
                        allowed_seed_url=None if is_seed else canonical_seed_url,
                    )
            except OffDomainRedirectError as exc:
                if is_seed:
                    raise
                skipped.append(SkippedUrl(url=current_url, reason=f"off-domain-redirect: {exc}"))
                continue
            except SSRFError as exc:
                if is_seed:
                    raise
                skipped.append(SkippedUrl(url=current_url, reason=f"ssrf-blocked: {exc}"))
                continue
            except CrawlError as exc:
                if is_seed:
                    raise
                errors.append(CrawlUrlError(url=current_url, error=str(exc)))
                continue

            visited.add(final_url)
            if is_seed:
                canonical_seed_url = final_url
            else:
                links_followed += 1

            document_md = format_page_markdown(title or final_url, final_url, body_md)
            est_pages = estimate_pages_from_text(document_md)

            if budget_used + est_pages > text_page_cap:
                skipped.append(
                    SkippedUrl(
                        url=final_url,
                        reason=(
                            f"{cap_reason}: {est_pages} estimated page(s) exceeds "
                            f"{text_page_cap - budget_used} remaining"
                        ),
                    )
                )
                stopped_reason = cap_reason
                break

            filename = url_to_filename(final_url, used_filenames)
            pages.append(
                CrawledPage(
                    url=final_url,
                    title=title or final_url,
                    filename=filename,
                    markdown=document_md,
                    characters=len(document_md),
                    estimated_pages=est_pages,
                    depth=depth,
                    links_found=len(raw_links),
                )
            )
            budget_used += est_pages

            if not crawl_same_domain or depth >= effective_max_depth:
                continue

            for raw_link in raw_links:
                try:
                    normalized_link = normalize_url(raw_link)
                except SSRFError:
                    # e.g., mailto:, javascript:, tel:
                    continue
                except CrawlError:
                    continue

                if not is_same_domain(normalized_link, canonical_seed_url):
                    skipped.append(SkippedUrl(url=normalized_link, reason="off-domain"))
                    continue
                if is_non_html_asset(normalized_link):
                    skipped.append(SkippedUrl(url=normalized_link, reason="non-html"))
                    continue
                if normalized_link in visited or normalized_link in queued:
                    continue

                try:
                    validator(normalized_link)
                except SSRFError as exc:
                    skipped.append(
                        SkippedUrl(url=normalized_link, reason=f"ssrf-blocked: {exc}")
                    )
                    continue
                except CrawlError:
                    continue

                links_discovered += 1
                queued.add(normalized_link)
                queue.append((normalized_link, depth + 1))

    finally:
        if pw_session is not None:
            pw_session.__exit__(None, None, None)

    domain = (urlsplit(canonical_seed_url).hostname or "").lower()
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    return CrawlResult(
        seed_url=seed_url,
        final_seed_url=canonical_seed_url,
        domain=domain,
        engine=chosen_engine,
        fallback_reason=fallback_reason,
        crawl_same_domain=crawl_same_domain,
        max_pages=effective_max_pages,
        max_depth=effective_max_depth,
        remaining_page_budget=effective_budget,
        total_estimated_pages=budget_used,
        links_discovered=links_discovered,
        links_followed=links_followed,
        stopped_reason=stopped_reason,
        elapsed_ms=elapsed_ms,
        pages=pages,
        skipped=skipped,
        errors=errors,
    )
