"""Per-paper analysis helpers: link verification, merging passes, link checks."""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import urlparse

from rapidfuzz import fuzz

from ..models import LinkCheck
from ..tools import fetch_page

DATASET_MATCH = 75   # token_set_ratio on names without citations
METHOD_MATCH = 92    # ratio on full names: keeps variants ("U-Net (RGB)" vs "U-Net (RGB+DEM)") apart
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
# A scheme as PDF text may give it, with spaces between any of its characters ("h t t p s : / /").
SCHEME_RE = re.compile(r"h\s*t\s*t\s*p\s*(?:s\s*)?:\s*/\s*/", re.I)
URL_END_RE = re.compile(r"[;,]\s|\s\(|[<>\"\u201c\u201d]|\s(?:and|or|accessed|retrieved)\s", re.I)   # where text follows a URL
BARE_URL_RE = re.compile(r"(?:www\.(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?|(?:[\w-]+\.)+github\.io(?:/\S*)?)", re.I)


# ---------------------------------------------------------------- text normalisation
def _norm_text(s: str) -> str:
    s = s.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    s = re.sub(r"-\s*\n\s*", "", s)                       # words hyphenated across lines
    s = re.sub(r"[‐‑‒–—]", "-", s)
    s = re.sub(r"[“”„]", '"', s).replace("’", "'").replace("‘", "'")
    return " ".join(s.lower().split())


def _plain(s: str) -> str:
    """Ligatures and other compatibility characters spelled out; invisible characters removed."""
    return re.sub(r"[\u00ad\u200b-\u200d\u2060\ufeff]", "", unicodedata.normalize("NFKC", s))


def _skeleton(url: str) -> str:
    """Only the letters and digits of an address, to recognise it however its text was damaged."""
    url = re.sub(r"^https?://(www\.)?", "", re.sub(r"\s+", "", _plain(url).lower()))
    return "".join(c for c in unicodedata.normalize("NFKD", url) if c.isalnum())    # accents drop out


def clean_link(link: str, targets: list[str] | None = None) -> str:
    """A link field as usable addresses (several are joined with "; "); other text is returned unchanged.

    PDF text puts spaces and line breaks inside addresses and writes ligatures for letters. `targets` are
    the addresses behind the PDF's hyperlinks: one with the same letters and digits is taken instead,
    which also restores characters the text extraction got wrong.
    """
    text = _plain(link or "").replace("\\", "").strip()
    starts = [m.start() for m in SCHEME_RE.finditer(text)]
    urls = []
    for a, b in zip(starts, [*starts[1:], len(text)]):
        url = re.sub(r"\s+", "", URL_END_RE.split(text[a:b])[0])
        urls.append(url)
    if not starts:
        compact = re.sub(r"\s+", "", text)
        if not BARE_URL_RE.fullmatch(compact):
            return text
        urls = ["https://" + compact]
    known = {_skeleton(t): t.strip() for t in targets or [] if SCHEME_RE.match(t.strip())}
    out = []
    for url in urls:
        url = url.rstrip(".,;")
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1].rstrip(".,;")
        out.append(known.get(_skeleton(url), url))
    return "; ".join(dict.fromkeys(out))


def clean_links(entries: list[dict], text: "PaperText") -> None:
    """Clean the link of every entry, in place."""
    for e in entries:
        if e.get("link"):
            e["link"] = clean_link(e["link"], text.targets)


def _norm_url(u: str) -> str:
    u = re.sub(r"^https?://(www\.)?", "", _plain(u).strip().lower())
    return re.sub(r"\s+", "", u).rstrip("/.")


def norm_url(u: str) -> str:
    return _norm_url(u)


def norm_urls(urls) -> list[str]:
    return [_norm_url(u.rstrip(".,;")) for u in urls]


def new_links(found: list[str] | None, seen: set[str]) -> list[str]:
    """The http(s) links of `found` not yet in `seen` (normalised), each once, in order."""
    out: list[str] = []
    for link in found or []:
        for url in URL_RE.findall(link or ""):
            u = url.rstrip(".,;")
            if _norm_url(u) not in seen and _norm_url(u) not in norm_urls(out):
                out.append(u)
    return out


class PaperText:
    """The extracted full text, prepared for excerpt and link lookups."""

    def __init__(self, text: str, targets: list[str] | None = None):
        self.raw = text
        self.targets = targets or []        # addresses behind the PDF's hyperlinks
        self.norm = _norm_text(text)
        self.compact = re.sub(r"\s+", "", _plain(text).lower())

    def has_excerpt(self, excerpt: str, min_score: int) -> bool:
        parts = [p for p in re.split(r"\.\.\.|…", excerpt) if len(p.strip()) >= 12]
        if not parts:
            return True
        return all(fuzz.partial_ratio(_norm_text(p), self.norm) >= min_score for p in parts)

    def has_link(self, link: str) -> bool:
        """Every address of the link is printed in the text or behind one of the PDF's hyperlinks."""
        printed = self.compact.replace("https://", "").replace("http://", "").replace("www.", "")
        behind = {_skeleton(t) for t in self.targets}
        urls = [u.rstrip(".,;") for u in URL_RE.findall(link)] or [link]
        return all(_norm_url(u) in printed or _skeleton(u) in behind for u in urls)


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


def fullest_pass(passes: list[list[dict]]) -> list[dict]:
    """The entries of the pass with the most links; among equals, of the pass with the most entries."""
    return list(max(passes, key=lambda p: (sum(_completeness(e)[0] for e in p), len(p)), default=[]))


def merge_analyses(passes: list[dict], min_votes: int, method_merge: str) -> tuple[list[dict], list[dict]]:
    """The datasets and methods of the passes, each merged by vote.

    Where the vote leaves none although passes listed some, those of the fullest pass are taken.
    """
    datasets, methods = ([p[kind] for p in passes] for kind in ("datasets", "methods"))
    return (merge_passes(datasets, "datasets", min_votes) or fullest_pass(datasets),
            largest_pass(methods) if method_merge == "largest_pass"
            else merge_passes(methods, "methods", min_votes) or fullest_pass(methods))


# ---------------------------------------------------------------- links
def link_entries(datasets: list[dict], methods: list[dict], landing: dict | None,
                 paper_links: list[dict] | None = None) -> list[tuple[str, dict]]:
    """(kind, entry) for every finding that can carry a link: the paper's own links first, then methods."""
    groups = (("paper link", paper_links), ("method", methods), ("dataset", datasets),
              ("landing page link", (landing or {}).get("links", [])))
    return [(kind, e) for kind, items in groups for e in items or [] if isinstance(e, dict)]


def collect_links(datasets: list[dict], methods: list[dict], landing: dict | None, limit: int,
                  paper_links: list[dict] | None = None) -> list[str]:
    """Each distinct URL once per paper (normalised), however many findings give it."""
    seen, out = set(), []
    candidates = [e.get("link") for _, e in link_entries(datasets, methods, landing, paper_links)]
    for link in candidates:
        for url in URL_RE.findall(link or ""):
            u = url.rstrip(".,;")
            if _norm_url(u) not in seen:
                seen.add(_norm_url(u))
                out.append(u)
    return out[:limit]


def name_of(url: str, datasets: list[dict], methods: list[dict], landing: dict | None,
            paper_links: list[dict] | None = None) -> str:
    """The name the paper or its landing page gives a link (the first finding that names it)."""
    key = _norm_url(url)
    for _, e in link_entries(datasets, methods, landing, paper_links):
        if any(_norm_url(u.rstrip(".,;")) == key for u in URL_RE.findall(e.get("link") or "")):
            return e.get("name", "")
    return ""


def cited_by(url: str, datasets: list[dict], methods: list[dict], landing: dict | None,
             paper_links: list[dict] | None = None) -> str:
    """Which findings give this link, and what they say it is (for the link checker)."""
    key = _norm_url(url)
    lines = []
    for kind, e in link_entries(datasets, methods, landing, paper_links):
        if any(_norm_url(u.rstrip(".,;")) == key for u in URL_RE.findall(e.get("link") or "")):
            label = next((", ".join(v) if isinstance(v, list) else str(v)
                          for k in ("roles", "role", "implementation_origin", "artifact_kind") if (v := e.get(k))), "")
            quote = f' - "{e["verbatim"]}"' if e.get("verbatim") else ""
            lines.append(f'- {kind} "{e.get("name", "?")}"' + (f" ({label})" if label else "") + quote)
    return "\n".join(lines) or "- (no finding names this link)"


def _urls(link: str | None) -> set[str]:
    return {_norm_url(u.rstrip(".,;")) for u in URL_RE.findall(link or "")}


def attach_link_checks(datasets: list[dict], methods: list[dict], landing: dict | None,
                       checks: list[dict], paper_links: list[dict] | None = None) -> list[dict]:
    """Give each dataset the checks of its own links (`link_assessment`); return the checks that stay in the pool.

    A check belongs to a dataset when its address is the dataset's link or when its `provides` names the dataset,
    so a link the paper prints in another form (or not at all) still reaches the dataset it gives.

    A check stays in the pool (the link checks of the paper) unless only datasets tell of it: a check of no dataset
    always stays (a link found on another page, whatever it gives), and one of a dataset stays when a paper link,
    a method or the landing page cites its address or when it provides a method.
    """
    attached: set[int] = set()
    for d in datasets:
        own, name = _urls(d.get("link")), _key_method(d.get("name", ""))
        mine = [c for c in checks if _norm_url(c.get("url", "")) in own
                or any(_key_method(n) == name for n in c.get("provides") or [])]
        attached.update(id(c) for c in mine)
        d["link_assessment"] = mine or None
    others = set().union(*(_urls(e.get("link")) for e in [*methods, *(paper_links or []), *((landing or {}).get("links") or [])]
                            if isinstance(e, dict)))
    method_names = {_key_method(m.get("name", "")) for m in methods}
    return [c for c in checks if id(c) not in attached or _norm_url(c.get("url", "")) in others
            or any(_key_method(n) in method_names for n in c.get("provides") or [])]


def all_link_checks(datasets: list[dict], checks: list[dict]) -> list[dict]:
    """Every check of a paper once per address: the stored `checks`, plus any a dataset still carries as
    `link_assessment` (an analysis made before the links had a stage of their own)."""
    seen: dict[str, dict] = {}
    for c in [*checks, *(c for d in datasets for c in d.get("link_assessment") or [])]:
        seen.setdefault(_norm_url(c.get("url", "")), c)
    return list(seen.values())


def printed_links(entries: list[dict], text: "PaperText") -> tuple[list[dict], list[str]]:
    """The links of `entries` once per address, with the names and kinds of its entries merged.

    Only addresses printed in the text or behind one of its hyperlinks are kept. Returns (kept, left out).
    """
    kept: dict[str, dict] = {}
    left_out: list[str] = []
    for e in entries:
        link = (e.get("link") or "").strip()
        urls = [u.rstrip(".,;") for u in URL_RE.findall(link)]
        if not urls:
            continue
        if not text.has_link(link):
            left_out.append(link)
            continue
        for u in urls:
            mine = kept.setdefault(_norm_url(u), {"name": e.get("name") or "", "artifact_kind": [], "link": u})
            mine["artifact_kind"] = list(dict.fromkeys([*mine["artifact_kind"], *(e.get("artifact_kind") or [])]))
            if e.get("name") and e["name"] not in mine["name"]:
                mine["name"] = "; ".join(x for x in (mine["name"], e["name"]) if x)
    return list(kept.values()), left_out


def split_link_checks(datasets: list[dict], methods: list[dict], landing: dict | None,
                      checks: list[dict], paper_links: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """(the checks of each dataset's links as `[{name, link_assessment}]`, the checks that stay in the paper's pool).

    The rules are those of `attach_link_checks`; the datasets are not changed.
    """
    copies = [dict(d) for d in datasets]
    pool = attach_link_checks(copies, methods, landing, checks, paper_links)
    return [{"name": d.get("name", ""), "link_assessment": d.get("link_assessment")} for d in copies], pool


def compose_datasets(datasets: list[dict], access: list[dict] | None = None,
                     obtainability: list[dict] | None = None, links: list[dict] | None = None) -> list[dict]:
    """Each dataset with its dataset access and obtainability assessment (matched by name), as the report shows it.

    `links` (the checks of each dataset's links) replace the `link_assessment` a dataset may carry from an
    analysis made before the links had a stage of their own; without them the dataset keeps its own.
    """
    def by_name(items: list[dict] | None) -> dict[str, dict]:
        return {i.get("name", ""): {k: v for k, v in i.items() if k != "name"} for i in items or []}

    acc, obt, lnk = by_name(access), by_name(obtainability), by_name(links)
    return [{**d, **lnk.get(d.get("name", ""), {}), "dataset_access": acc.get(d.get("name", "")),
             "obtainability_assessment": obt.get(d.get("name", ""))} for d in datasets]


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


def match_reference(name: str, reference: dict[str, dict]) -> dict | None:
    """The reference entry for a dataset name: the same key, or the same acronym given in parentheses.

    Similar names are not matched: a different name is a different dataset until the researcher says otherwise.
    """
    k = dataset_key(name)
    if k in reference:
        return reference[k]
    aliases = dataset_aliases(name)
    for key, e in reference.items():
        if aliases & ({key} | dataset_aliases(e.get("name", ""))):
            return e
    return None


def source_access(name: str, derived_from: list[str] | None, reference: dict[str, dict], order: list[str]) -> dict | None:
    """The catalogue's route to the sources of a dataset the authors prepared, as one dataset-access entry.

    No search is made: only sources the catalogue already holds (by exact name or acronym) are used. The entry
    describes the sources, not the prepared data, and takes the least open access among them (`order` lists the
    access labels from the most open).
    """
    found = []
    for src in derived_from or []:
        e = match_reference(src, reference)
        if e and e not in found:
            found.append(e)
    if not found:
        return None
    rank = {label: i for i, label in enumerate(order)}
    worst = max(found, key=lambda e: rank.get(e.get("access"), len(order)))
    return {
        "name": name,
        "summary": "Route to its source (the prepared data itself is not in the catalogue): "
                   + " | ".join(f"{e.get('name')}: {e.get('summary')}" for e in found),
        "access": worst.get("access"),
        "access_notes": " | ".join(f"{e.get('name')}: {e.get('access_notes')}" for e in found),
        "source_url": next((e.get("source_url") for e in found if e.get("source_url")), None),
    }


def research_block(item: dict) -> str:
    """One dataset as the researcher gets it: the name the paper gives, the source it names, how the paper describes it."""
    lines = [f"- name: {item.get('name', '')}"]
    if item.get("source"):
        lines.append(f"  source: {item['source']}")
    if item.get("description"):
        lines.append(f"  described in the paper as: {item['description']}")
    return "\n".join(lines)
