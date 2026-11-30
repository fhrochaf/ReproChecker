"""Fixed models: outputs whose shape is part of the pipeline itself.

Everything domain-related (datasets, methods, labels, verdicts) is defined
per run in `definitions.yaml` and built by `reprochecker.definitions`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ScopusQuery(BaseModel):
    query: str = Field(description="A Scopus advanced-search query string, e.g. TITLE-ABS-KEY(...) AND PUBYEAR > 2015")
    rationale: str = Field(description="Two to four sentences explaining how the query covers the request")


class LinkCheck(BaseModel):
    """Result of resolving a reported link (computed in code by the link-check stage)."""

    url: str
    status: Literal["RESOLVES", "BROKEN", "REDIRECTS_GENERIC", "LOGIN_REQUIRED", "BLOCKED", "ARCHIVE_ONLY", "UNCHECKED"]
    http_status: int | None = None
    final_url: str | None = None
    note: str | None = None


# Models an agents.yaml entry may name as `output_model`, besides the schemas in definitions.yaml.
FIXED_OUTPUT_MODELS: dict[str, type[BaseModel]] = {m.__name__: m for m in (ScopusQuery,)}
