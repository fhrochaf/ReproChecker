"""Code repositories and data records, read from their APIs instead of their web pages.

Text extraction from these pages drops parts that decide what they hold (a repository's file list,
a record's related links). `repository_page` gives those from the GitHub and Zenodo APIs:

- a GitHub repository or one of its directories: details, every file, releases and README;
- a Zenodo record: details, files, related identifiers and description.

Other addresses, and addresses the API cannot answer, give None so the caller reads the web page.
`GITHUB_TOKEN` is optional; without it GitHub allows 60 requests an hour.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from urllib.parse import quote, unquote, urlparse

import httpx

GITHUB_API = "https://api.github.com"
ZENODO_API = "https://zenodo.org/api/records"
# A directory with more files than this shows only the first ones and a count of the rest by type.
MAX_FILES_PER_DIRECTORY = 60
SHOWN_OF_A_LONG_DIRECTORY = 30
MAX_LISTED = 2000
MAX_README_CHARS = 60_000
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".rar", ".7z")
# Replaced by tests.
TRANSPORT: httpx.BaseTransport | None = None


class Unavailable(Exception):
    """The API did not answer the request."""


def _get(url: str, timeout: float, accept: str = "application/json") -> httpx.Response:
    headers = {"Accept": accept, "User-Agent": "reprochecker"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token and url.startswith(GITHUB_API):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers, transport=TRANSPORT) as c:
            r = c.get(url)
    except httpx.HTTPError as e:
        raise Unavailable(type(e).__name__) from e
    if r.status_code != 200:
        limited = r.status_code in (403, 429) and r.headers.get("x-ratelimit-remaining") == "0"
        raise Unavailable("request limit reached" if limited else f"HTTP {r.status_code}")
    return r


# ---------------------------------------------------------------- GitHub
def github_target(url: str) -> tuple[str, str, str | None, str] | None:
    """(owner, repository, ref, directory) of a repository or directory address, else None."""
    u = urlparse(url.strip())
    if u.netloc.lower() not in ("github.com", "www.github.com"):
        return None
    parts = [unquote(p) for p in u.path.split("/") if p]
    if len(parts) < 2 or not (len(parts) == 2 or (parts[2] == "tree" and len(parts) > 3)):
        return None
    owner, repo = parts[0], parts[1].removesuffix(".git")
    if len(parts) == 2:
        return owner, repo, None, ""
    return owner, repo, parts[3], "/".join(parts[4:])


def _file_list(entries: list[dict], directory: str) -> list[str]:
    """One line per file, by path; long directories are shortened and interpreter caches counted."""
    prefix = f"{directory}/" if directory else ""
    folders: dict[str, list[tuple[str, int]]] = {}
    cached = 0
    for e in entries:
        path = e.get("path", "")
        if e.get("type") == "tree" or not path.startswith(prefix):
            continue
        if "__pycache__/" in path:
            cached += 1
            continue
        folder, _, name = path.rpartition("/")
        folders.setdefault(folder, []).append((name, e.get("size") or 0))
    lines: list[str] = []
    for folder in sorted(folders):
        files = sorted(folders[folder])
        base = f"{folder}/" if folder else ""
        shown = files if len(files) <= MAX_FILES_PER_DIRECTORY else files[:SHOWN_OF_A_LONG_DIRECTORY]
        lines += [f"{base}{name} ({size} bytes)" for name, size in shown]
        if rest := files[len(shown):]:
            kinds = Counter(os.path.splitext(name)[1] or "no extension" for name, _ in rest)
            lines.append(f"{base}... {len(rest)} more files: " + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
    if len(lines) > MAX_LISTED:
        # Shallow paths first: they name the parts of the repository.
        cut = len(lines) - MAX_LISTED
        lines = sorted(sorted(lines, key=lambda x: x.split(" (")[0].count("/"))[:MAX_LISTED])
        lines.append(f"... {cut} more lines not shown")
    if cached:
        lines.append(f"(__pycache__ directories: {cached} compiled files)")
    return lines


def _releases(releases: list[dict]) -> list[str]:
    lines = []
    for rel in releases:
        lines.append(f"- {rel.get('tag_name')}: {rel.get('name') or ''}".rstrip())
        lines += [f"  {a.get('name')} ({a.get('size')} bytes) {a.get('browser_download_url')}"
                  for a in rel.get("assets") or []]
    return lines


def _github(owner: str, repo: str, ref: str | None, directory: str, timeout: float) -> str:
    api = f"{GITHUB_API}/repos/{quote(owner)}/{quote(repo)}"
    info = _get(api, timeout).json()
    tree = _get(f"{api}/git/trees/{quote(ref or info.get('default_branch') or 'HEAD')}?recursive=1", timeout).json()
    files = _file_list(tree.get("tree") or [], directory)
    if directory and not files:
        raise Unavailable("no such directory")
    try:
        releases = _releases(_get(f"{api}/releases?per_page=10", timeout).json())
    except Unavailable as e:
        releases = [f"(not retrieved: {e})"]
    readme_url = f"{api}/readme/{quote(directory)}" if directory else f"{api}/readme"
    try:
        readme = _get(readme_url + (f"?ref={quote(ref)}" if ref else ""), timeout,
                      accept="application/vnd.github.raw+json").text
    except Unavailable as e:
        readme = "(none)" if str(e) == "HTTP 404" else f"(not retrieved: {e})"
    if len(readme) > MAX_README_CHARS:
        readme = readme[:MAX_README_CHARS] + "\n... (README cut)"
    head = [f"Repository: {info.get('full_name')}" + (f", directory {directory}" if directory else ""),
            f"Owner: {(info.get('owner') or {}).get('login')}",
            f"Description: {info.get('description') or '(none)'}",
            f"Homepage: {info.get('homepage') or '(none)'}",
            f"License: {(info.get('license') or {}).get('name') or '(none)'}",
            f"Fork: {'yes' if info.get('fork') else 'no'}",
            f"Created: {info.get('created_at')}  Last push: {info.get('pushed_at')}"]
    listed = "The complete file list" + (" (the API cut it: there are more files)" if tree.get("truncated") else "")
    return "\n".join([*head, "", f"{listed}:", *(files or ["(no files)"]),
                      "", "Releases:", *(releases or ["(none)"]), "", "README:", readme])


# ---------------------------------------------------------------- Zenodo
def zenodo_record(url: str) -> str | None:
    """The record number of a record page or Zenodo DOI address, else None.

    A private-link token in the address is never sent to the API: the open record answers without it.
    """
    u = urlparse(url.strip())
    host, path = u.netloc.lower(), unquote(u.path).rstrip("/")
    if host in ("doi.org", "dx.doi.org"):
        m = re.fullmatch(r"/10\.5281/zenodo\.(\d+)", path, re.I)
    elif host in ("zenodo.org", "www.zenodo.org"):
        m = re.fullmatch(r"/records?/(\d+)", path)
    else:
        return None
    return m.group(1) if m else None


def _zenodo(record: str, timeout: float) -> str:
    from .tools import html_text

    data = _get(f"{ZENODO_API}/{record}", timeout).json()
    meta = data.get("metadata") or {}
    if meta.get("access_right") != "open" or not data.get("files"):
        # Restricted, embargoed or without visible files: the page (with a private link) may show more.
        raise Unavailable(f"record is {meta.get('access_right') or 'unreadable'} or shows no files")
    page = f"https://zenodo.org/records/{data.get('id', record)}"
    files = []
    for f in data.get("files") or []:
        name = f.get("key") or ""
        line = f"{name} ({f.get('size')} bytes) {page}/files/{quote(name)}?download=1"
        if name.lower().endswith(ARCHIVES):
            line += f"  contents listed at {page}/preview/{quote(name)}"
        files.append(line)
    related = [f"{r.get('relation')}: {r.get('identifier')}" for r in meta.get("related_identifiers") or []]
    lines = [f"Zenodo record: {page}",
             f"Title: {meta.get('title')}",
             f"Creators: {'; '.join(c.get('name', '') for c in meta.get('creators') or [])}",
             f"Type: {(meta.get('resource_type') or {}).get('type')}",
             f"DOI: {data.get('doi')}",
             f"Version: {meta.get('version') or '(not given)'}  Published: {meta.get('publication_date')}",
             f"Access: {meta.get('access_right')}",
             f"License: {(meta.get('license') or {}).get('id') or '(none)'}",
             "", "Files (the download addresses are the data itself: do not fetch them; an archive's contents "
             "are listed at its preview address):", *(files or ["(none visible)"]),
             "", "Related identifiers:", *(related or ["(none)"]),
             "", "Description:", html_text(meta.get("description") or "", page)]
    if meta.get("notes"):
        lines += ["", "Notes:", html_text(meta["notes"], page)]
    return "\n".join(lines)


# ---------------------------------------------------------------- entry point
def repository_page(url: str, timeout: float = 30.0) -> tuple[str, str] | None:
    """(how it was retrieved, text) for a GitHub repository or Zenodo record, else None.

    Raises Unavailable when the address is one of these but the API did not answer.
    """
    if target := github_target(url):
        return "GitHub API", _github(*target, timeout)
    if record := zenodo_record(url):
        return "Zenodo API", _zenodo(record, timeout)
    return None
