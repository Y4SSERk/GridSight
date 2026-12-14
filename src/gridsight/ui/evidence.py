"""How an answer's evidence is shown: citation chips, source cards, figures, the citation check.

Every value that comes from the API is escaped before it reaches HTML.
"""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from gridsight.ui import common as c

CITATION_RE = re.compile(
    r"\[DOC:\s*(?P<doc>[^\]\s]+)\s+REV:\s*(?P<rev>[^\]\s]+)\s+"
    r"PAGE:\s*(?P<page>\d+)\s+ELEM:\s*(?P<elem>[^\]\s]+)\]"
)


def citations_in(answer: str) -> list[str]:
    seen: list[str] = []
    for m in CITATION_RE.finditer(answer):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    return seen


def with_citation_pills(answer: str, evidence: list[dict[str, Any]], msg_index: int = 0) -> str:
    """Each full citation becomes a small emerald chip ``n · p.42`` (markdown badge).

    The number is the source card's number when the cited element is among the sources; such a
    chip links to ``#src-<msg>-<n>``, an anchor inside that card's evidence, so a click scrolls to
    the card and the browser opens its <details>. No raw HTML is produced: the answer is rendered
    by st.markdown without unsafe_allow_html.
    """
    index = {e["element_id"]: i + 1 for i, e in enumerate(evidence)}
    extra: dict[str, int] = {}

    def pill(m: re.Match[str]) -> str:
        elem = m.group("elem")
        badge = f":green-badge[{index.get(elem, 0)} · p.{m.group('page')}]"
        if elem in index:
            return f" [{badge}](#src-{msg_index}-{index[elem]})"
        n = extra.setdefault(elem, len(evidence) + len(extra) + 1)
        return f" :green-badge[{n} · p.{m.group('page')}]"

    return CITATION_RE.sub(pill, answer)


def source_card(i: int, n: int, el: dict[str, Any]) -> str:
    """A native <details> card: the browser expands it in place, without a Streamlit rerun.

    Cards of one answer share a ``name``, so opening one closes the others (accordion).
    Every API value is escaped.
    """
    channel = c.MATCH_TYPE_LABELS.get(el.get("match_type", ""), el.get("match_type", ""))
    plain = re.sub(r"[*_`#|>]+", " ", el.get("content_text", ""))
    snippet = " ".join(plain.split())[:80] or el["element_id"]
    doc, page, elem = el["document_id"], str(el["page_number"]), el["element_id"]
    figure = (
        f'<p class="md-src-fig">{c.dot("g")}figure {n} is shown below the sources</p>'
        if el.get("has_asset")
        else ""
    )
    return (
        f'<details class="md-src" name="src-{i}">'
        f'<summary><span class="md-n"><i>{n}</i>{c.esc(channel)}</span>'
        f"<b>{c.esc(snippet)}</b><small>{c.esc(doc)} · p.{c.esc(page)}</small></summary>"
        # the jump marker sits outside .md-src-body (whose slide-in transform would make it the
        # marker's reference box) but still inside <details>, so the browser opens the card
        f'<span class="md-src-anchor" id="src-{i}-{n}"></span>'
        f'<div class="md-src-body"><div class="md-cite">[DOC: {c.esc(doc)} · PAGE: {c.esc(page)}'
        f" · ELEM: {c.esc(elem)}]</div>"
        f'<div class="md-excerpt">{c.esc(el.get("content_text", ""))}</div>{figure}</div>'
        "</details>"
    )


def render_sources(i: int, evidence: list[dict[str, Any]]) -> None:
    cards = "".join(source_card(i, n, el) for n, el in enumerate(evidence, start=1))
    st.markdown(f'<div class="md-srcs">{cards}</div>', unsafe_allow_html=True)
    for n, el in enumerate(evidence, start=1):
        if el.get("has_asset"):
            _figure(i, n, el)


def _figure(i: int, n: int, el: dict[str, Any]) -> None:
    """A cited figure shown in the thread (through the API, which checks access)."""
    data, err = c.figure_bytes(el["document_id"], el["element_id"])
    with st.container(key=f"fig_{i}_{n}"):
        if data is None:
            c.card("neutral", "Figure unavailable", c.esc(err or ""))
            return
        st.image(data, width="stretch")
        st.markdown(
            f'<div class="md-figcap"><span><i>{n}</i>{c.esc(el["element_id"])} · '
            f"{c.esc(el['document_id'])} · page {c.esc(str(el['page_number']))}</span>"
            "<span>reference from the manual</span></div>",
            unsafe_allow_html=True,
        )


def render_verification(report: dict[str, Any] | None) -> None:
    if not report:
        return
    total = report["total_citations"]
    if total == 0:
        c.card(
            "neutral",
            "No citations in this answer",
            "Nothing in it is tied to a page of the manuals: check it before acting on it.",
        )
    elif report["is_valid"]:
        c.card(
            "ok",
            f'<span class="md-shield"></span><b>{total} citation{"s" if total != 1 else ""} '
            "verified</b>",
            "Each points to a real element on the right page of the active revision.",
        )
    else:
        issues = "".join(
            f"<li><code>{c.esc(str(x.get('citation', '')))}</code> "
            f"{c.esc(str(x.get('status', '')))} · {c.esc(str(x.get('details', '')))}</li>"
            for x in report.get("invalid_citations", [])
        ) + "".join(
            f"<li>code <code>{c.esc(str(x.get('code', '')))}</code> in "
            f"<code>{c.esc(str(x.get('citation', '')))}</code> · {c.esc(str(x.get('reason', '')))}</li>"
            for x in report.get("unsupported_claims", [])
        )
        c.card(
            "warm",
            f"{c.dot('w')}<b>{report['valid_count']} of {total} citations verified</b>",
            "Some citations or technical claims could not be matched to the active revision."
            + (f'<ul class="md-issues">{issues}</ul>' if issues else ""),
        )
