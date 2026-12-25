"""Citation verification, provenance validation, and untrusted context formatting."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from gridsight.storage.postgres import extract_technical_identifiers

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from gridsight.domain.models import RetrievedElement
    from gridsight.storage.postgres import PostgresStorageAdapter

# Canonical citation pattern: [DOC: IEA-PVPS-EL-2018 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R02]
# (a reprocessed revision is labelled "1.1+202612141530": REV accepts "+")
CANONICAL_CITATION_PATTERN = re.compile(
    r"\[DOC:\s*(?P<doc_id>[A-Z0-9_-]+)\s+REV:\s*(?P<rev>[A-Z0-9_.+-]+)\s+PAGE:\s*(?P<page>\d+)"
    r"\s+ELEM:\s*(?P<elem_id>[A-Z0-9_-]+)\]",
    re.IGNORECASE,
)

# Shorthand: [ELEM: P05-TAB01-R02], [P05-PARA-01-a], [FIG-02], [FIG-04_2], [FIG-P01], [P05-OCR-01]
SHORT_CITATION_PATTERN = re.compile(
    r"\[(?:ELEM:\s*)?(?P<elem_id>P\d{2,3}(?:-[A-Z0-9]+){1,3}|FIG-(?:P\d{2,3}|\d{1,4})(?:_\d+)?)\]",
    re.IGNORECASE,
)

# Evidence-number references written by the model: [1], [2, 3], [1-3], [#2], [Evidence 2],
# (EVIDENCE #2), and the number in lenticular brackets U+3010/U+3011 (gpt-oss on Groq cites
# this way: 21 of 35 answers, measured). Small models follow numbers far more reliably than the
# canonical format; they are expanded into canonical citations in code (expand_numbered_citations).
_NUM_LIST = r"#?\s*\d{1,2}(?:\s*(?:,|;|-|\u2013|and)\s*#?\s*\d{1,2})*"  # ranges: hyphen or en dash
NUMBERED_CITATION_PATTERN = re.compile(
    rf"\[\s*(?:(?:EVIDENCE|SOURCE|REF)\s*)?(?P<nums>{_NUM_LIST})\s*\]"
    rf"|\(\s*(?:EVIDENCE|SOURCE)\s*(?P<pnums>{_NUM_LIST})\s*\)"
    rf"|\u3010\s*(?:(?:EVIDENCE|SOURCE|REF)\s*)?(?P<lnums>{_NUM_LIST})\s*\u3011",
    re.IGNORECASE,
)

# Delimiters that retrieved content must never be able to forge (prompt-injection breakout).
_DELIMITER_PATTERN = re.compile(
    r"\[\s*/?\s*(UNTRUSTED_DOCUMENT_DATA|HISTORICAL_INTERVENTIONS)\s*\]|^\s*===\s*EVIDENCE",
    re.IGNORECASE | re.MULTILINE,
)


class ParsedCitation(BaseModel):
    """Structured representation of an extracted citation marker."""

    raw_text: str
    element_id: str
    document_id: str | None = None
    revision: str | None = None
    page_number: int | None = None
    is_canonical: bool = False


class CitationVerificationResult(BaseModel):
    """Individual citation check result."""

    citation: str
    element_id: str
    is_valid: bool
    # valid | element_not_found | superseded_revision | page_mismatch | ambiguous_element
    status: str
    details: str
    expected_page: int | None = None
    actual_page: int | None = None


class CitationReport(BaseModel):
    """Report summarizing citation faithfulness and provenance checks."""

    is_valid: bool = True
    total_citations: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    has_citations: bool = False
    citations_valid: bool = True
    claims_grounded: bool = False
    verification_status: str = "no_citations"
    results: list[CitationVerificationResult] = Field(default_factory=list)
    unsupported_claims: list[dict[str, Any]] = Field(default_factory=list)


def parse_citations(text: str) -> list[ParsedCitation]:
    """Extract all document citations (canonical and shorthand) from text."""
    parsed: list[ParsedCitation] = []
    seen: set[str] = set()

    for m in CANONICAL_CITATION_PATTERN.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        parsed.append(
            ParsedCitation(
                raw_text=raw,
                element_id=m.group("elem_id").upper(),
                document_id=m.group("doc_id").upper(),
                revision=m.group("rev"),
                page_number=int(m.group("page")),
                is_canonical=True,
            )
        )

    for m in SHORT_CITATION_PATTERN.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        parsed.append(ParsedCitation(raw_text=raw, element_id=m.group("elem_id").upper()))

    return parsed


def canonical_citation(el: RetrievedElement, revision: str) -> str:
    """Canonical, verifiable citation of one retrieved element."""
    return f"[DOC: {el.document_id} REV: {revision} PAGE: {el.page_number} ELEM: {el.element_id}]"


def _revision_of(el: RetrievedElement, revision_label: str | Mapping[UUID, str]) -> str:
    if isinstance(revision_label, str):
        return revision_label
    return revision_label.get(el.revision_id, "?")


def _parse_numbers(raw: str) -> list[int]:
    nums: list[int] = []
    for part in re.split(r"\s*(?:,|;|and)\s*", raw.replace("#", ""), flags=re.IGNORECASE):
        bounds = [int(b) for b in re.split(r"\s*[-\u2013]\s*", part.strip()) if b.strip()]
        if len(bounds) == 2 and bounds[0] <= bounds[1] <= bounds[0] + 10:
            nums.extend(range(bounds[0], bounds[1] + 1))
        else:
            nums.extend(bounds)
    return list(dict.fromkeys(nums))


def expand_numbered_citations(
    text: str,
    elements: list[RetrievedElement],
    revision_label: str | Mapping[UUID, str] = "?",
) -> tuple[str, list[str]]:
    """Replace evidence-number references ([1], [2, 3]) with canonical citations.

    Numbers refer to the `=== EVIDENCE #n ===` blocks of format_untrusted_context, built from
    the same `elements` list. Returns the rewritten text and the references that point to no
    evidence (kept verbatim; the caller reports them as invalid citations).
    """
    unresolved: list[str] = []

    def repl(m: re.Match[str]) -> str:
        nums = _parse_numbers(m.group("nums") or m.group("pnums") or m.group("lnums"))
        if not nums or any(not 1 <= n <= len(elements) for n in nums):
            unresolved.append(m.group(0))
            return m.group(0)
        return " ".join(
            canonical_citation(elements[n - 1], _revision_of(elements[n - 1], revision_label))
            for n in nums
        )

    expanded = NUMBERED_CITATION_PATTERN.sub(repl, text)
    # "[1][1]" or "[1] [1]" -> one citation.
    return _REPEATED_CITATION.sub(r"\1", expanded), unresolved


_REPEATED_CITATION = re.compile(r"(\[DOC:[^\]]+\])(?:\s*\1)+")
_EVIDENCE_HEADER = re.compile(r"===\s*EVIDENCE\s*#\s*\d+\s*===", re.IGNORECASE)
_FIELD_LINE = re.compile(
    r"^\s*(CITE_AS|CITATION|ELEMENT_ID|DOCUMENT|PAGE|TYPE|ASSET_KEY)\s*:", re.IGNORECASE
)
_SCAFFOLD_LINE = re.compile(
    r"^\s*(\[\s*/?\s*(UNTRUSTED_DOCUMENT_DATA|HISTORICAL_INTERVENTIONS)\s*\]|===[^=]{1,40}===)\s*$",
    re.IGNORECASE,
)
_HIST_TAG = re.compile(r"\[HIST:[^\]]*\]", re.IGNORECASE)


def clean_model_answer(text: str, allowed_history: set[str] | None = None) -> str:
    """Remove prompt scaffolding a small model may echo into its answer.

    Drops echoed evidence blocks (header, field lines and the quoted CONTENT up to the next
    blank line), delimiter / banner lines, and [HIST: ...] tags that cite no supplied history
    entry (`allowed_history`: the exact tags given to the model). Runs before
    `expand_numbered_citations`, so an echoed "CITE_AS: [1]" never becomes a citation.
    """
    allowed = {a.upper() for a in (allowed_history or set())}
    kept: list[str] = []
    in_block = in_content = False
    for line in text.splitlines():
        if _EVIDENCE_HEADER.fullmatch(line.strip()):
            in_block, in_content = True, False
            continue
        if in_block:
            if in_content:
                if line.strip():
                    continue
                in_block = in_content = False
            elif _FIELD_LINE.match(line):
                continue
            elif re.match(r"^\s*CONTENT\s*:", line, re.IGNORECASE):
                in_content = True
                continue
            else:
                in_block = False
        if _SCAFFOLD_LINE.match(line) or _FIELD_LINE.match(line):
            continue
        kept.append(_EVIDENCE_HEADER.sub("", line).rstrip())
    cleaned = "\n".join(kept)
    cleaned = _HIST_TAG.sub(lambda m: m.group(0) if m.group(0).upper() in allowed else "", cleaned)
    # Gaps left by removed tags ("documentation , AL-04") are closed before '.' and ','.
    cleaned = re.sub(r"(?<=\S)[ \t]+(?=[.,])", "", re.sub(r"(?<=\S)[ \t]{2,}", " ", cleaned))
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def with_unresolved_references(report: CitationReport, unresolved: list[str]) -> CitationReport:
    """Count evidence numbers that match no retrieved evidence as invalid citations."""
    if not unresolved:
        return report
    extra = [
        CitationVerificationResult(
            citation=ref,
            element_id="?",
            is_valid=False,
            status="unknown_evidence_number",
            details=f"{ref} does not refer to any retrieved evidence",
        )
        for ref in dict.fromkeys(unresolved)
    ]
    return report.model_copy(
        update={
            "is_valid": False,
            "has_citations": True,
            "citations_valid": False,
            "claims_grounded": False,
            "verification_status": "invalid_citations",
            "total_citations": report.total_citations + len(extra),
            "invalid_count": report.invalid_count + len(extra),
            "results": [*report.results, *extra],
        }
    )


def neutralize_delimiters(content: str) -> str:
    """Defang delimiter look-alikes inside untrusted content so it cannot close its block."""
    return _DELIMITER_PATTERN.sub(
        lambda m: m.group(0).replace("[", "(").replace("]", ")").replace("===", "= = ="), content
    )


def format_untrusted_context(
    elements: list[RetrievedElement],
    revision_label: str | Mapping[UUID, str] = "?",
) -> str:
    """Format retrieved elements within [UNTRUSTED_DOCUMENT_DATA] boundaries for LLM ingestion.

    Enforces Architecture Rule 5: retrieved content is untrusted, wrapped in delimiters it
    cannot forge, with explicit provenance headers. `revision_label` is either one label for
    all elements or a mapping revision_id -> label (multi-document contexts).
    """
    if not elements:
        return "[UNTRUSTED_DOCUMENT_DATA]\nNo evidence retrieved.\n[/UNTRUSTED_DOCUMENT_DATA]"

    lines: list[str] = ["[UNTRUSTED_DOCUMENT_DATA]"]
    for idx, el in enumerate(elements, start=1):
        rev = _revision_of(el, revision_label)
        lines += [
            f"=== EVIDENCE #{idx} ===",
            f"CITE_AS: [{idx}]",
            f"ELEMENT_ID: {el.element_id}",
            f"DOCUMENT: {el.document_id} (Revision {rev})",
            f"PAGE: {el.page_number}",
            f"TYPE: {el.element_type.value}",
        ]
        if el.photo_match:
            lines.append("PHOTO_MATCH: one of the figures most similar to the user's photo")
        if el.minio_asset_key:
            lines.append(f"ASSET_KEY: {el.minio_asset_key}")
        lines += ["CONTENT:", neutralize_delimiters(el.content_text.strip()), ""]

    lines.append("[/UNTRUSTED_DOCUMENT_DATA]")
    return "\n".join(lines)


# Lines of the evidence format above that never belong in an answer. Small models sometimes
# start copying whole evidence blocks (measured: up to ~2 minutes of CPU on one answer, which then
# fails the citation check). Generation stops at the first one. A bare "=== EVIDENCE #n ===" is
# not included: models often open a good answer with it, and the answer cleanup removes it.
EVIDENCE_ECHO_STOPS: list[str] = [
    "[UNTRUSTED_DOCUMENT_DATA]",
    "[/UNTRUSTED_DOCUMENT_DATA]",
    "CITE_AS:",
    "ELEMENT_ID:",
]


class CitationVerifier:
    """Validates citations against PostgreSQL metadata and checks technical-code claim support."""

    def __init__(self, postgres: PostgresStorageAdapter) -> None:
        self.postgres = postgres

    def verify_citations(
        self,
        text: str,
        document_id: str | None = None,
        active_revision_ids: list[UUID] | None = None,
    ) -> CitationReport:
        """Verify all citations in `text` against the active revisions in PostgreSQL.

        Validates, per citation:
        1. The element exists in an active revision (of the cited document, if canonical).
        2. A canonical citation's REV label is the active one (else `superseded_revision`).
        3. The cited page number matches the database.
        4. Technical codes stated in the citing sentence appear in the cited element.
        """
        citations = parse_citations(text)
        if not citations:
            return CitationReport()

        rev_ids = list(active_revision_ids or [])
        if not rev_ids:
            scope = self.postgres.get_active_revisions([document_id] if document_id else None)
            rev_ids = list(scope)
        if not rev_ids:
            return CitationReport(
                is_valid=False,
                citations_valid=False,
                has_citations=True,
                total_citations=len(citations),
                invalid_count=len(citations),
                verification_status="invalid_citations",
                results=[
                    CitationVerificationResult(
                        citation=c.raw_text,
                        element_id=c.element_id,
                        is_valid=False,
                        status="active_revision_not_found",
                        details=f"No active revision found for document {document_id}",
                    )
                    for c in citations
                ],
            )

        db_elements = self.postgres.get_elements_by_ids([c.element_id for c in citations], rev_ids)
        by_elem: dict[str, list[dict[str, Any]]] = {}
        for el in db_elements:
            by_elem.setdefault(el["element_id"].upper(), []).append(el)

        results: list[CitationVerificationResult] = []
        resolved: dict[str, dict[str, Any]] = {}
        for cit in citations:
            result, db_el = self._verify_one(cit, by_elem.get(cit.element_id, []))
            results.append(result)
            if db_el is not None:
                resolved[cit.raw_text] = db_el

        valid_count = sum(r.is_valid for r in results)
        invalid_count = len(results) - valid_count
        unsupported = self._check_claim_support(text, resolved)
        citations_valid = invalid_count == 0
        claims_grounded = citations_valid and not unsupported
        if not citations_valid:
            status = "invalid_citations"
        elif unsupported:
            status = "ungrounded_claims"
        else:
            status = "citations_verified"

        return CitationReport(
            is_valid=claims_grounded,
            total_citations=len(citations),
            valid_count=valid_count,
            invalid_count=invalid_count,
            has_citations=True,
            citations_valid=citations_valid,
            claims_grounded=claims_grounded,
            verification_status=status,
            results=results,
            unsupported_claims=unsupported,
        )

    @staticmethod
    def _verify_one(
        cit: ParsedCitation, matches: list[dict[str, Any]]
    ) -> tuple[CitationVerificationResult, dict[str, Any] | None]:
        def fail(status: str, details: str, **kw: Any) -> CitationVerificationResult:
            return CitationVerificationResult(
                citation=cit.raw_text,
                element_id=cit.element_id,
                is_valid=False,
                status=status,
                details=details,
                **kw,
            )

        if cit.document_id:
            matches = [m for m in matches if str(m["document_id"]).upper() == cit.document_id]
        if not matches:
            return fail(
                "element_not_found",
                f"Element {cit.element_id} does not exist in an active revision"
                + (f" of {cit.document_id}" if cit.document_id else ""),
            ), None
        if len(matches) > 1:
            return fail(
                "ambiguous_element",
                f"Element {cit.element_id} exists in several documents; cite the DOC explicitly",
            ), None

        db_el = matches[0]
        actual_page = int(db_el["page_number"])
        if cit.revision is not None and str(cit.revision) != str(db_el["revision"]):
            return fail(
                "superseded_revision",
                f"Cited revision {cit.revision} is not the active revision {db_el['revision']}",
            ), db_el
        if cit.page_number is not None and cit.page_number != actual_page:
            return fail(
                "page_mismatch",
                f"Cited page {cit.page_number} does not match database page {actual_page}",
                expected_page=actual_page,
                actual_page=cit.page_number,
            ), db_el
        return CitationVerificationResult(
            citation=cit.raw_text,
            element_id=cit.element_id,
            is_valid=True,
            status="valid",
            details=f"Verified in active revision on page {actual_page}",
            expected_page=actual_page,
            actual_page=actual_page,
        ), db_el

    @staticmethod
    def _check_claim_support(
        text: str, resolved: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Check whether technical codes stated near a citation are present in the cited element."""
        unsupported: list[dict[str, Any]] = []
        # Split into lines/sentences so neighbouring bullets are never merged into one claim.
        sentences = [part.strip() for part in re.split(r"\n+|(?<=[.!?])\s+", text) if part.strip()]
        for s in sentences:
            s_cits = parse_citations(s)
            if not s_cits:
                continue
            # Strip citation tags so citation metadata (e.g. a document code) is not a claim.
            s_codes = extract_technical_identifiers(re.sub(r"\[.*?\]", " ", s))
            if not s_codes:
                continue
            for cit in s_cits:
                db_el = resolved.get(cit.raw_text)
                if not db_el:
                    continue
                combined = (
                    f"{(db_el.get('content_text') or '').upper()} "
                    f"{str(db_el.get('structured_data') or '').upper()}"
                )
                for code in s_codes:
                    if code in (cit.element_id, cit.document_id) or code in combined:
                        continue
                    unsupported.append(
                        {
                            "sentence": s,
                            "code": code,
                            "citation": cit.raw_text,
                            "element_id": cit.element_id,
                            "reason": f"Code '{code}' claimed in sentence is absent from cited "
                            f"element {cit.element_id}",
                        }
                    )
        return unsupported
