"""Tools available to agents in agents.yaml (`tools: [fetch_url]`, `tools: [web_search]`)."""

from __future__ import annotations

import os
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx
from langchain_core.tools import tool

from .repositories import Unavailable, github_target, repository_page

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36")
# Pages are cut only beyond this size (a full article page is ~50-120k characters).
MAX_PAGE_CHARS = 250_000
# A response is read only up to this size: a link may point to a data archive of many gigabytes.
MAX_BODY_BYTES = 5_000_000


class _TextExtractor(HTMLParser):
    """Readable text of an HTML page; links are kept inline as `text (url)`."""

    SKIP = {"script", "style", "noscript", "svg", "head"}
    BLOCK = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "td", "th"}

    def __init__(self, base: str):
        super().__init__()
        self.base, self.out, self.skip, self.href = base, [], 0, None

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "a":
            self.href = dict(attrs).get("href")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "a" and self.href:
            if not self.href.startswith(("#", "javascript:", "mailto:")):
                self.out.append(f" ({urljoin(self.base, self.href)})")
            self.href = None

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.out.append(" ".join(data.split()) + " ")

    def text(self) -> str:
        lines = [" ".join(l.split()) for l in "".join(self.out).splitlines()]
        return "\n".join(l for l in lines if l)


def html_text(markup: str, base: str) -> str:
    """Readable text of an HTML fragment, links kept."""
    p = _TextExtractor(base)
    p.feed(markup)
    p.close()
    return p.text()


def fetch_page(url: str, timeout: float = 30.0) -> tuple[int | None, str, str]:
    """(HTTP status, final URL, readable text). Status None when the request failed."""
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as c, \
                c.stream("GET", url) as r:
            ctype = r.headers.get("content-type", "")
            readable = not ctype or any(k in ctype for k in ("html", "xml", "json")) or ctype.startswith("text/")
            if readable:
                data = bytearray()
                for chunk in r.iter_bytes():
                    data += chunk
                    if len(data) > MAX_BODY_BYTES:
                        break
                text = bytes(data[:MAX_BODY_BYTES]).decode(r.encoding or "utf-8", errors="replace")
                size = f"{len(data)} bytes read" + (", cut" if len(data) > MAX_BODY_BYTES else "")
            else:
                size = r.headers.get("content-length", "unknown size")
            status, final = r.status_code, str(r.url)
    except httpx.HTTPError as e:
        return None, url, f"Request failed: {type(e).__name__}"
    if not readable:
        return status, final, f"(non-text content: {ctype}, {size} bytes; not downloaded)"
    if "html" in ctype or "xml" in ctype or not ctype:
        return status, final, html_text(text, final)
    return status, final, text


def tavily_extract(url: str, timeout: float = 20.0) -> str | None:
    """Page content as markdown (links kept) via Tavily Extract, or None if unavailable or it failed."""
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return None
    try:
        from tavily import TavilyClient

        res = TavilyClient(api_key=key).extract(urls=url, extract_depth="basic", format="markdown", timeout=timeout)
        results = res.get("results") or []
        return results[0].get("raw_content") if results else None
    except Exception:  # noqa: BLE001 - fall back to a direct fetch
        return None


def read_page(url: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    """A page's full readable text with links kept, headed by how it was retrieved.

    GitHub repositories and Zenodo records are read from their APIs (`repositories.py`). Other
    pages: Tavily Extract first (clean markdown), a direct request if that is unavailable or fails.
    A repository whose API did not answer is requested directly, since extraction drops its file list.
    The text is cut only beyond `max_chars`, and the cut is marked.
    """
    failed, body = None, None
    try:
        if found := repository_page(url):
            head, body = f"URL: {url}\nRetrieved via: {found[0]}\n", found[1]
    except Unavailable as e:
        failed = str(e)
    repository = github_target(url) is not None
    if body is None and not (failed and repository):
        if body := tavily_extract(url):
            head = f"URL: {url}\nRetrieved via: Tavily Extract\n"
    if not body:
        status, final, body = fetch_page(url)
        head = f"URL: {url}\nFinal URL: {final}\nHTTP status: {status}\nRetrieved via: direct request\n"
        if failed and repository:
            head += (f"Note: the complete file list could not be retrieved ({failed}). This page shows at most "
                     "the top level: do not conclude that files are absent; fetch its directories.\n")
    size = len(body)
    if size > max_chars:
        body = body[:max_chars] + f"\n... (cut at {max_chars} of {size} characters)"
    return f"{head}Length: {size} characters\n\n{body}"


@tool
def fetch_url(url: str) -> str:
    """Fetch a web page (publication landing page, repository, data page) and return its readable text,
    with links kept. Use it to inspect pages; follow links by fetching them."""
    return read_page(url)


@tool
def web_search(query: str) -> str:
    """Search the web; returns the top results with title, URL and a content snippet."""
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return "Web search is not configured (TAVILY_API_KEY is not set)."
    from tavily import TavilyClient

    res = TavilyClient(api_key=key).search(query, max_results=5)
    parts = [f"- {r.get('title')}\n  {r.get('url')}\n  {(r.get('content') or '')[:600]}" for r in res.get("results", [])]
    return "\n".join(parts) or "No results."


FACTORIES = {"fetch_url": lambda: fetch_url, "web_search": lambda: web_search}
