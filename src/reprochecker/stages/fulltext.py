"""Full texts: find each included paper's PDF and read its text.

Full texts live in one directory as `<EID>.pdf` (or `<EID>.txt`): the
configured publications directory (`fulltext.pdf_dir`), or `pdfs/` in the run
directory. Sources, in order (the first one that yields a usable text wins):
1. `<EID>.pdf` / `<EID>.txt` already in that directory (e.g. added by hand);
2. Elsevier Article Retrieval API for ScienceDirect DOIs (`10.1016/...`), with
   the Scopus API key: the PDF if the full PDF is returned, otherwise the full
   text as plain text (API keys often get only a one-page PDF preview, but the
   complete text);
3. Unpaywall's best open-access PDF, if a contact e-mail is configured.
Downloads are saved into the same directory. The masterlist stores only the
file name, never a path.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import httpx

from ..config import RunConfig
from ..tools import USER_AGENT

MIN_PAGES = 3  # Elsevier returns a one-page preview when not entitled
MIN_TEXT_CHARS = 15_000  # plain-text full texts shorter than this are abstracts only


def _valid_pdf(data: bytes) -> bool:
    if not data.startswith(b"%PDF") or len(data) < 10_000:
        return False
    try:
        from pypdf import PdfReader

        return len(PdfReader(io.BytesIO(data)).pages) >= MIN_PAGES
    except Exception:  # noqa: BLE001 - unreadable PDF
        return False


def _download(url: str, timeout: float, headers: dict | None = None) -> bytes | None:
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout,
                          headers={"User-Agent": USER_AGENT, **(headers or {})}) as c:
            r = c.get(url)
        return r.content if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


def acquire(eid: str, doi: str, pdf_dir: Path, cfg: RunConfig) -> tuple[str, str]:
    """Find the PDF for one paper. Returns (file name or "", source)."""
    target = pdf_dir / f"{eid}.pdf"
    text_target = pdf_dir / f"{eid}.txt"
    rel = target.name
    if target.exists() and _valid_pdf(target.read_bytes()):
        return rel, "publications directory"
    if text_target.exists() and len(text_target.read_text(encoding="utf-8", errors="replace")) >= MIN_TEXT_CHARS:
        return text_target.name, "publications directory"
    doi = (doi or "").strip()
    if not doi:
        return "", "no DOI"
    if cfg.fulltext.elsevier_api and doi.lower().startswith("10.1016/"):
        key = os.environ.get(cfg.scopus.api_key_env, "").strip()
        headers = {"X-ELS-APIKey": key, "Accept": "application/pdf"}
        token = os.environ.get(cfg.scopus.insttoken_env, "").strip()
        if token:
            headers["X-ELS-Insttoken"] = token
        url = f"https://api.elsevier.com/content/article/doi/{doi}"
        data = _download(url, cfg.fulltext.timeout_s, headers)
        if data and _valid_pdf(data):
            target.write_bytes(data)
            return rel, "Elsevier API (PDF)"
        data = _download(url, cfg.fulltext.timeout_s, {**headers, "Accept": "text/plain"})
        text = data.decode("utf-8", errors="replace") if data else ""
        if len(text) >= MIN_TEXT_CHARS:
            text_target.write_text(text, encoding="utf-8")
            return text_target.name, "Elsevier API (text)"
    email = os.environ.get(cfg.fulltext.unpaywall_email_env, "").strip() if cfg.fulltext.unpaywall_email_env else ""
    if email:
        try:
            r = httpx.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, timeout=cfg.fulltext.timeout_s)
            loc = (r.json().get("best_oa_location") or {}) if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            loc = {}
        pdf_url = loc.get("url_for_pdf")
        if pdf_url:
            data = _download(pdf_url, cfg.fulltext.timeout_s)
            if data and _valid_pdf(data):
                target.write_bytes(data)
                return rel, "Unpaywall"
    return "", "not found"


def pdf_links(pdf_path: Path) -> list[str]:
    """The web addresses behind the hyperlinks of a PDF (empty if there are none or they cannot be read)."""
    if pdf_path.suffix.lower() != ".pdf":
        return []
    from pypdf import PdfReader

    found: dict[str, None] = {}
    try:
        for page in PdfReader(str(pdf_path)).pages:
            for ref in page.get("/Annots") or []:
                uri = ref.get_object().get("/A", {}).get("/URI")
                if uri and str(uri).lower().startswith("http"):
                    found[str(uri)] = None
    except Exception:  # noqa: BLE001 - hyperlinks only help to repair addresses
        pass
    return list(found)


def extract_text(pdf_path: Path) -> str:
    if pdf_path.suffix.lower() == ".txt":
        return pdf_path.read_text(encoding="utf-8", errors="replace")
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)
