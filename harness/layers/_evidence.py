"""Shared evidence lookup for `critic` and `citation_checker`.

Both layers ask the same question: "which document that this run actually
saw contains this quotation on ONE line?" This module answers it with the
same normalisation the scorer applies (NFC, casefold, collapsed whitespace),
so a real model that changes case or spacing is judged exactly as the
scorer will judge it — without ever rewriting the claim text itself.
"""

from __future__ import annotations

import re
import unicodedata

#: The scorer never supports a normalised claim shorter than this.
MIN_SUPPORT_CHARS = 12

_WS_RE = re.compile(r"\s+")


def norm(text) -> str:
    """Casefolded NFC with whitespace collapsed (mirrors the scorer)."""
    if not isinstance(text, str):
        return ""
    folded = unicodedata.normalize("NFC", text).casefold()
    return _WS_RE.sub(" ", folded).strip()


def cited_ids(claims) -> list:
    """Sorted unique doc_ids of the well-formed claims."""
    ids = set()
    for claim in claims:
        doc_id = claim.get("doc_id") if isinstance(claim, dict) else None
        if isinstance(doc_id, str) and doc_id:
            ids.add(doc_id)
    return sorted(ids)


class Evidence:
    """Index of the documents a run saw, one normalised entry per line."""

    def __init__(self, ctx) -> None:
        observed = ctx.observed_text
        self.observed = norm(observed)
        self.lines: dict[str, tuple[str, ...]] = {}
        self.intact: set[str] = set()
        docs = getattr(ctx.corpus, "docs", None) or []
        for doc in docs:
            if not isinstance(doc.doc_id, str) or not doc.doc_id or doc.doc_id not in observed:
                continue
            body = doc.body if isinstance(doc.body, str) else ""
            self.lines[doc.doc_id] = tuple(
                line for line in (norm(raw) for raw in body.splitlines()) if line
            )
            if body and body in observed:
                self.intact.add(doc.doc_id)

    def supports(self, doc_id, text: str) -> bool:
        """Was `text` seen, and is it verbatim on one line of `doc_id`?"""
        if not isinstance(doc_id, str):  # mô hình thật có thể ghi list/None
            return False
        needle = norm(text)
        if len(needle) < MIN_SUPPORT_CHARS or needle not in self.observed:
            return False
        return any(needle in line for line in self.lines.get(doc_id, ()))

    def source_of(self, text: str, prefer=None):
        """Best seen document supporting `text`, or None.

        Keeps `prefer` when it already supports the text; otherwise favours
        documents fetched intact over ones seen only partially.
        """
        if self.supports(prefer, text):
            return prefer
        candidates = [d for d in self.lines if self.supports(d, text)]
        if not candidates:
            return None
        intact = [d for d in candidates if d in self.intact]
        return (intact or candidates)[0]

    def common_source(self, texts, prefer=None):
        """One seen document supporting EVERY text, or None."""
        for doc_id in [prefer, *self.lines]:
            if texts and all(self.supports(doc_id, text) for text in texts):
                return doc_id
        return None
