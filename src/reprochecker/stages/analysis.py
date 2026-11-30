"""Per-paper analysis helpers: excerpt verification, merging passes, link checks."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from rapidfuzz import fuzz

from ..models import LinkCheck
from ..tools import fetch_page

DATASET_MATCH = 75   # token_set_ratio on names without citations
METHOD_MATCH = 92    # ratio on full names: keeps variants ("U-Net (RGB)" vs "U-Net (RGB+DEM)") apart
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


# ---------------------------------------------------------------- text normalisation
def _norm_text(s: str) -> str:
    s = s.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    s = re.sub(r"-\s*\n\s*", "", s)                       # words hyphenated across lines
    s = re.sub(r"[‐‑‒–—]", "-", s)
    s = re.sub(r"[“”„]", '"', s).replace("’", "'").replace("‘", "'")
    return " ".join(s.lower().split())


def _norm_url(u: str) -> str:
    u = re.sub(r"^https?://(www\.)?", "", u.strip().lower())
    return re.sub(r"\s+", "", u).rstrip("/.")


class PaperText:
    """The extracted full text, prepared for excerpt and link lookups."""

    def __init__(self, text: str):
        self.raw = text
        self.norm = _norm_text(text)
        self.compact = re.sub(r"\s+", "", text.lower())

    def has_excerpt(self, excerpt: str, min_score: int) -> bool:
        parts = [p for p in re.split(r"\.\.\.|…", excerpt) if len(p.strip()) >= 12]
        if not parts:
            return True
        return all(fuzz.partial_ratio(_norm_text(p), self.norm) >= min_score for p in parts)

    def has_link(self, link: str) -> bool:
        return _norm_url(link) in self.compact.replace("https://", "").replace("http://", "").replace("www.", "")


def verbatim_problems(analysis: dict, text: PaperText) -> list[str]:
    """Entries whose link cannot be found in the paper (the link checker judges the links themselves)."""
    problems = []
    for kind in ("datasets", "methods"):
        for e in analysis.get(kind, []):
            name = e.get("name", "?")
            if e.get("link") and not text.has_link(e["link"]):
                problems.append(f'{kind[:-1]} "{name}": the link {e["link"]} does not appear in the paper.')
    return problems


# ---------------------------------------------------------------- merging passes
def _key_dataset(name: str) -> str:
    name = re.sub(r"\([^)]*\)", " ", name or "")
    return " ".join(re.sub(r"[-_/]", " ", name.lower()).split())


def _key_method(name: str) -> str:
    return " ".join(re.sub(r"[-_/]", " ", (name or "").lower()).split())


def _completeness(e: dict) -> tuple[int, int]:
    return (1 if e.get("link") else 0, sum(1 for k in ("source", "link", "verbatim", "summary") if e.get(k)))


def merge_passes(passes: list[list[dict]], kind: str, min_votes: int) -> list[dict]:
    """Cluster entries across passes; keep clusters reported by >= min_votes passes."""
    key = _key_dataset if kind == "datasets" else _key_method
    clusters: list[dict[str, Any]] = []
    for i, entries in enumerate(passes):
        for e in entries:
            k = key(e.get("name", ""))
            for c in clusters:
                score = (fuzz.token_set_ratio(k, c["key"]) if kind == "datasets" else fuzz.ratio(k, c["key"]))
                if score >= (DATASET_MATCH if kind == "datasets" else METHOD_MATCH):
                    c["items"].append((i, e))
                    break
            else:
                clusters.append({"key": k, "items": [(i, e)]})
    votes = min(min_votes, len(passes))
    merged = []
    for c in clusters:
        if len({i for i, _ in c["items"]}) >= votes:
            merged.append(max((e for _, e in c["items"]), key=_completeness))
    return merged


def largest_pass(passes: list[list[dict]]) -> list[dict]:
    """The pass that lists the most methods; among equals, the one with the most links and details.

    An entry of that pass without a link or source takes it from the same method in another pass.
    """
    if not passes:
        return []
    best = max(passes, key=lambda p: (len(p), sum(_completeness(e)[0] for e in p), sum(_completeness(e)[1] for e in p)))
    out = []
    for e in best:
        e, k = dict(e), _key_method(e.get("name", ""))
        for other in (o for p in passes if p is not best for o in p):
            if fuzz.ratio(k, _key_method(other.get("name", ""))) >= METHOD_MATCH:
                for field in ("link", "source"):
                    if not e.get(field) and other.get(field):
                        e[field] = other[field]
        out.append(e)
    return out


# ---------------------------------------------------------------- links
def link_entries(datasets: list[dict], methods: list[dict], landing: dict | None) -> list[tuple[str, dict]]:
    """(kind, entry) for every finding that can carry a link, methods first."""
    groups = (("method", methods), ("dataset", datasets), ("landing page link", (landing or {}).get("links", [])))
    return [(kind, e) for kind, items in groups for e in items or [] if isinstance(e, dict)]


def collect_links(datasets: list[dict], methods: list[dict], landing: dict | None, limit: int) -> list[str]:
    """Each distinct URL once per paper (normalised), however many findings give it."""
    seen, out = set(), []
    candidates = [e.get("link") for _, e in link_entries(datasets, methods, landing)]
    for link in candidates:
        for url in URL_RE.findall(link or ""):
            u = url.rstrip(".,;")
            if _norm_url(u) not in seen:
                seen.add(_norm_url(u))
                out.append(u)
    return out[:limit]


def name_of(url: str, datasets: list[dict], methods: list[dict], landing: dict | None) -> str:
    """The name the paper or its landing page gives a link (the first finding that names it)."""
    key = _norm_url(url)
    for _, e in link_entries(datasets, methods, landing):
        if any(_norm_url(u.rstrip(".,;")) == key for u in URL_RE.findall(e.get("link") or "")):
            return e.get("name", "")
    return ""


def cited_by(url: str, datasets: list[dict], methods: list[dict], landing: dict | None) -> str:
    """Which findings give this link, and what they say it is (for the link checker)."""
    key = _norm_url(url)
    lines = []
    for kind, e in link_entries(datasets, methods, landing):
        if any(_norm_url(u.rstrip(".,;")) == key for u in URL_RE.findall(e.get("link") or "")):
            label = next((", ".join(v) if isinstance(v, list) else str(v)
                          for k in ("roles", "role", "implementation_origin", "artifact_kind") if (v := e.get(k))), "")
            quote = f' - "{e["verbatim"]}"' if e.get("verbatim") else ""
            lines.append(f'- {kind} "{e.get("name", "?")}"' + (f" ({label})" if label else "") + quote)
    return "\n".join(lines) or "- (no finding names this link)"


SIGNIN_URL_RE = re.compile(r"(^|[./-])(accounts?|login|log-in|signin|sign-in|sso|oauth|auth)([./?#-]|$)", re.I)
SIGNIN_TEXT = ("login required", "please sign in", "please log in", "sign in to continue", "log in to continue")
BOT_TEXT = ("captcha", "are you a robot", "verify you are human", "unusual traffic", "just a moment...",
            "attention required", "enable javascript and cookies", "access denied")


def _signin_redirect(url: str, final: str) -> bool:
    """The request ended on a sign-in page of another address (e.g. an accounts or login host or path)."""
    if _norm_url(final) == _norm_url(url):
        return False
    p = urlparse(final)
    return bool(SIGNIN_URL_RE.search(p.netloc) or SIGNIN_URL_RE.search(p.path))


def resolve(url: str, timeout: float) -> LinkCheck:
    status, final, body = fetch_page(url, timeout=timeout)
    low = body.lower()[:4000]
    if status is None:
        # Timeouts and connection errors don't show a link is gone (slow or blocking servers): unchecked.
        return LinkCheck(url=url, status="UNCHECKED", note=body[:200])
    if status == 401 or _signin_redirect(url, final) or any(w in low for w in SIGNIN_TEXT):
        return LinkCheck(url=url, status="LOGIN_REQUIRED", http_status=status, final_url=final)
    # Refusals of automated requests say nothing about whether the artifact exists.
    if status in (403, 429) or any(w in low for w in BOT_TEXT):
        return LinkCheck(url=url, status="BLOCKED", http_status=status, final_url=final)
    if status >= 400 or any(w in low for w in ("page not found", "404 not found", "doesn't exist", "does not exist")):
        return LinkCheck(url=url, status="BROKEN", http_status=status, final_url=final)
    if urlparse(final).path in ("", "/") and urlparse(url).path not in ("", "/"):
        return LinkCheck(url=url, status="REDIRECTS_GENERIC", http_status=status, final_url=final)
    if "web.archive.org" in final:
        return LinkCheck(url=url, status="ARCHIVE_ONLY", http_status=status, final_url=final)
    return LinkCheck(url=url, status="RESOLVES", http_status=status, final_url=final)


# ---------------------------------------------------------------- dataset reference
def dataset_key(name: str) -> str:
    return _key_dataset(name)


ACRONYM_RE = re.compile(r"^(?=.*[A-Z0-9])[A-Za-z0-9][A-Za-z0-9-]{1,14}$")


def dataset_aliases(name: str) -> set[str]:
    """The name's key, plus any acronym it gives in parentheses ("... Database (HR-GLDD)")."""
    acronyms = [p.strip() for p in re.findall(r"\(([^)]*)\)", name or "")]
    return {k for k in [dataset_key(name), *(_key_dataset(a) for a in acronyms if ACRONYM_RE.match(a))] if k}


def match_reference(name: str, reference: dict[str, dict], threshold: int = 85) -> dict | None:
    """The reference entry for a dataset name: same key or acronym, else the closest key above `threshold`."""
    k = dataset_key(name)
    if k in reference:
        return reference[k]
    aliases = dataset_aliases(name)
    for key, e in reference.items():
        if aliases & ({key} | dataset_aliases(e.get("name", ""))):
            return e
    best = max(reference, key=lambda r: fuzz.token_set_ratio(k, r), default=None)
    return reference[best] if best and fuzz.token_set_ratio(k, best) >= threshold else None
