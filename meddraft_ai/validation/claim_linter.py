"""Verification-language, quantifier/superlative, interval-overlap, and sidedness linter.

Deterministic Stage 5 guard preventing unbacked "verified/confirmed" assertions,
uncomputed "only/all/none/best/tightest" superlatives, superiority claims over
overlapping SD/CI intervals, and undeclared or contradictory test sidedness.
Exports ``claim_lint_report.json`` and ``claim_lint_report.csv``.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text
from meddraft_ai.validation.claim_ledger import ClaimLedger

CLAIM_LINT_CSV_COLUMNS: tuple[str, ...] = (
    "finding_id",
    "line_number",
    "section",
    "severity",
    "rule_code",
    "matched_phrase",
    "sentence",
    "message",
    "human_verified",
    "human_override",
)

_VERIF_WORD_RE = re.compile(
    r"\b(verified|confirmed|reproduced|re-?derived|all\s+(?:\d+\s+)?dois?\s+resolve)\b",
    re.IGNORECASE,
)
_FUTURE_OR_NEGATED_RE = re.compile(
    r"(?:"
    r"\b(?:will|shall|to)\s+(?:be\s+)?|\bnot\s+(?:yet\s+)?|\bunverified\b|"
    r"\bcould\s+not\s+(?:be\s+)?|\bcannot\s+(?:be\s+)?|\bnever\s+|\bremain[s]?\s+to\s+be\s+|\bpending\s+"
    r")$",
    re.IGNORECASE,
)
_DOI_CLAIM_RE = re.compile(r"\ball\s+(?:\d+\s+)?dois?\s+resolve\b", re.IGNORECASE)
_EXEC_ID_TOKEN_RE = re.compile(r"\bexec(?:ution)?_[A-Za-z0-9_-]{3,}\b", re.IGNORECASE)

_SUPERLATIVE_RE = re.compile(
    r"\b(only|all|none|every|best|tightest|highest|lowest|entire|whole)\b",
    re.IGNORECASE,
)
_MIN_SUPERLATIVES = frozenset({"tightest", "lowest"})
_MAX_SUPERLATIVES = frozenset({"highest", "best"})
_BOILERPLATE_QUANTIFIER_RE = re.compile(
    r"\b(?:all\s+(?:analyses|models|tests|p[\-\s]?values)\s+were|all\s+statistical\s+tests)\b",
    re.IGNORECASE,
)

_SUPERIORITY_RE = re.compile(
    r"\b(beats?|beating|outperform(?:s|ed|ing)?|superior\s+to|wins?\s+over|won\s+over|outscor(?:es?|ed|ing)|exceed(?:s|ed|ing)?\s+[^.\n]{0,30}?\bon\s+every)\b",
    re.IGNORECASE,
)
_MEAN_SD_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)"
)
_BRACKET_CI_RE = re.compile(
    r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]"
)
_TEXT_CI_RE = re.compile(
    r"\bCI\b[:\s=]*([-+]?\d+(?:\.\d+)?)\s*(?:–|-|to)\s*([-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_TEST_RE = re.compile(
    r"\b(Mann[\-\s]*Whitney(?:\s+U)?|Wilcoxon(?:\s+rank[\-\s]*sum)?|(?:Student'?s?\s+|Welch'?s?\s+|independent\s+|paired\s+)?t[\-\s]*test)\b",
    re.IGNORECASE,
)
_PVAL_RE = re.compile(r"\bp\s*[=<>≤]\s*0?\.\d+", re.IGNORECASE)
_SIDEDNESS_TWO_RE = re.compile(r"\b(two[\-\s]*sided|two[\-\s]*tailed)\b", re.IGNORECASE)
_SIDEDNESS_ONE_RE = re.compile(r"\b(one[\-\s]*sided|one[\-\s]*tailed)\b", re.IGNORECASE)

_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_REFERENCES_HEADING_RE = re.compile(r"^(?:References|Bibliography)\b", re.IGNORECASE)


@dataclass
class ClaimLintViolation:
    finding_id: str
    line_number: int
    section: str
    rule_code: str
    matched_phrase: str
    sentence: str
    message: str
    severity: str = "error"
    human_verified: int = 0
    human_override: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimLintReport:
    verdict: TriStateVerdict = "VACUOUS"
    sentences_checked: int = 0
    violations: list[ClaimLintViolation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "sentences_checked": self.sentences_checked,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Claim, Verification & Statistical Wording Lint: {self.verdict}",
            "",
            f"- Sentences checked: {self.sentences_checked}",
            f"- Violations: {len(self.violations)}",
            "",
        ]
        for v in self.violations:
            lines.append(
                f"- **[{v.finding_id} | L{v.line_number} | {v.section} | {v.rule_code}]** "
                f"`{v.matched_phrase}` — {v.message}\n  Sentence: {v.sentence}"
            )
        return "\n".join(lines).strip() + "\n"


def _extract_intervals(sentence: str) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for m in _MEAN_SD_RE.finditer(sentence):
        mean = float(m.group(1))
        sd = abs(float(m.group(2)))
        intervals.append((mean - sd, mean + sd))
    for m in _BRACKET_CI_RE.finditer(sentence):
        lo, hi = float(m.group(1)), float(m.group(2))
        intervals.append((min(lo, hi), max(lo, hi)))
    for m in _TEXT_CI_RE.finditer(sentence):
        lo, hi = float(m.group(1)), float(m.group(2))
        intervals.append((min(lo, hi), max(lo, hi)))
    return intervals


def _intervals_overlap(intervals: Sequence[tuple[float, float]]) -> bool:
    for i in range(len(intervals)):
        a_lo, a_hi = intervals[i]
        for j in range(i + 1, len(intervals)):
            b_lo, b_hi = intervals[j]
            if max(a_lo, b_lo) <= min(a_hi, b_hi):
                return True
    return False


def _detect_sidedness(text: str) -> Optional[str]:
    has_two = bool(_SIDEDNESS_TWO_RE.search(text or ""))
    has_one = bool(_SIDEDNESS_ONE_RE.search(text or ""))
    if has_two and has_one:
        return "mixed"
    if has_two:
        return "two-sided"
    if has_one:
        return "one-sided"
    return None


def _is_superlative_backed_by_table(
    word: str,
    sentence: str,
    table_columns: Optional[Mapping[str, Sequence[float]]],
    verified_superlatives: Optional[Iterable[str]],
) -> bool:
    sent_low = sentence.lower()
    if verified_superlatives:
        for ok_phrase in verified_superlatives:
            if ok_phrase and ok_phrase.strip().lower() in sent_low:
                return True

    if not table_columns:
        return False

    w_low = word.lower()
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", sentence)]
    if not nums:
        return False

    for col_name, col_vals in table_columns.items():
        if not col_vals:
            continue
        clean_col = [float(v) for v in col_vals]
        col_low = col_name.lower().replace("_", " ")
        # Column relevance check: column name or words overlap sentence
        col_tokens = [tok for tok in re.split(r"[\s_]+", col_low) if len(tok) >= 2]
        if not any(tok in sent_low for tok in col_tokens):
            continue
        if w_low in _MIN_SUPERLATIVES:
            target = min(clean_col)
            if any(abs(n - target) <= 1e-6 for n in nums):
                return True
        elif w_low in _MAX_SUPERLATIVES:
            target = max(clean_col)
            if any(abs(n - target) <= 1e-6 for n in nums):
                return True
    return False


def export_claim_lint_report(report: ClaimLintReport, audit_dir: Path | str) -> tuple[Path, Path]:
    """Write ``claim_lint_report.json`` and ``claim_lint_report.csv``."""
    out = Path(audit_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "claim_lint_report.json"
    csv_path = out / "claim_lint_report.csv"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CLAIM_LINT_CSV_COLUMNS))
        writer.writeheader()
        for v in report.violations:
            row = v.to_dict()
            writer.writerow({col: row.get(col, "") for col in CLAIM_LINT_CSV_COLUMNS})
    return json_path, csv_path


def lint_claims(
    draft_text: str,
    *,
    execution_id: str = "",
    ledger: Optional[ClaimLedger] = None,
    reference_summary: Optional[Mapping[str, Any]] = None,
    table_columns: Optional[Mapping[str, Sequence[float]]] = None,
    verified_superlatives: Optional[Iterable[str]] = None,
    audit_dir: Optional[Path | str] = None,
) -> ClaimLintReport:
    """Run verification-language, superlative, overlapping-interval, and sidedness checks."""
    text = normalize_scientific_text(draft_text or "")
    report = ClaimLintReport()
    if not text.strip():
        report.verdict = "VACUOUS"
        return report

    # Pre-scan Methods section for declared test sidedness
    methods_lines: list[str] = []
    cur_sec = "Document"
    has_section_headers = False
    for raw_line in text.splitlines():
        hm = _HEADING_RE.match(raw_line)
        if hm:
            cur_sec = hm.group(2).strip()
            if len(hm.group(1)) >= 2 or re.match(
                r"^(?:abstract|introduction|background|methods?|materials|results?|findings?|discussion|conclusions?|references?|bibliography)\b",
                cur_sec,
                re.IGNORECASE,
            ):
                has_section_headers = True
            continue
        if "method" in cur_sec.lower():
            methods_lines.append(raw_line)
    methods_sidedness = _detect_sidedness("\n".join(methods_lines))

    ledger_has_exec = False
    if ledger is not None:
        ledger_has_exec = any(
            bool((r.execution_id or "").strip()) and r.status in ("COMPUTED", "READ_FROM_SOURCE")
            for r in ledger.records
        )

    doi_summary_clean: Optional[bool] = None
    if reference_summary is not None:
        n_total = int(reference_summary.get("n_total", 0) or 0)
        n_resolved = int(reference_summary.get("n_resolved", 0) or 0)
        failed = list(reference_summary.get("failed_dois") or [])
        doi_summary_clean = (n_total > 0 and n_resolved == n_total and len(failed) == 0)

    current_section = "Document"
    in_references = False
    idx = 0

    def _add_violation(
        line_no: int,
        section: str,
        rule_code: str,
        matched_phrase: str,
        sentence: str,
        message: str,
    ) -> None:
        nonlocal idx
        idx += 1
        report.violations.append(
            ClaimLintViolation(
                finding_id=f"VL-{idx:03d}",
                line_number=line_no,
                section=section,
                rule_code=rule_code,
                matched_phrase=matched_phrase,
                sentence=sentence,
                message=message,
            )
        )

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        hm = _HEADING_RE.match(stripped)
        if hm:
            current_section = hm.group(2).strip()
            if _REFERENCES_HEADING_RE.match(current_section):
                in_references = True
            else:
                in_references = False
            continue
        if in_references:
            continue

        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])", stripped):
            sent = sentence.strip()
            if not sent:
                continue
            report.sentences_checked += 1

            # Gate A: Verification-language guard
            vm = _VERIF_WORD_RE.search(sent)
            if vm:
                prefix = sent[max(0, vm.start() - 32) : vm.start()]
                if not _FUTURE_OR_NEGATED_RE.search(prefix):
                    is_doi_all_claim = bool(_DOI_CLAIM_RE.search(sent))
                    has_exec = bool((execution_id or "").strip()) or bool(_EXEC_ID_TOKEN_RE.search(sent)) or ledger_has_exec
                    if is_doi_all_claim and doi_summary_clean is False:
                        _add_violation(
                            line_no,
                            current_section,
                            "UNBACKED_VERIFICATION_CLAIM",
                            vm.group(0),
                            sent,
                            "Prose claims all DOIs resolve, contradicting failed/incomplete reference summary.",
                        )
                    elif not has_exec or (is_doi_all_claim and doi_summary_clean is not True and not (execution_id or "").strip()):
                        _add_violation(
                            line_no,
                            current_section,
                            "UNBACKED_VERIFICATION_CLAIM",
                            vm.group(0),
                            sent,
                            "Verification/confirmation claim requires a non-empty execution_id or backing tool report.",
                        )

            # Gate B: Quantifier / superlative flagger in Results/Discussion (or unsectioned text)
            sec_low = current_section.lower()
            in_target_sec = (
                not has_section_headers
                or any(k in sec_low for k in ("result", "discussion", "conclusion", "finding", "response"))
            )
            if in_target_sec and not _BOILERPLATE_QUANTIFIER_RE.search(sent) and re.search(r"\d", sent):
                sm = _SUPERLATIVE_RE.search(sent)
                if sm and not _is_superlative_backed_by_table(
                    sm.group(1), sent, table_columns, verified_superlatives
                ):
                    _add_violation(
                        line_no,
                        current_section,
                        "UNVERIFIED_SUPERLATIVE",
                        sm.group(1),
                        sent,
                        f"Quantifier/superlative '{sm.group(1)}' paired with numeric claim requires full-column table verification.",
                    )

            # Gate C: Overlapping CI / SD superiority check
            sup = _SUPERIORITY_RE.search(sent)
            if sup:
                intervals = _extract_intervals(sent)
                if len(intervals) >= 2 and _intervals_overlap(intervals):
                    _add_violation(
                        line_no,
                        current_section,
                        "OVERLAPPING_INTERVAL_SUPERIORITY",
                        sup.group(1),
                        sent,
                        f"Superiority claim ('{sup.group(1)}') paired with overlapping SD/CI intervals {intervals}.",
                    )

            # Gate D: Hypothesis test sidedness check
            tm = _TEST_RE.search(sent)
            if tm and _PVAL_RE.search(sent):
                local_side = _detect_sidedness(sent)
                if local_side == "mixed":
                    _add_violation(
                        line_no,
                        current_section,
                        "CONFLICTING_TEST_SIDEDNESS",
                        tm.group(1),
                        sent,
                        "Sentence states both one-sided and two-sided test assumptions.",
                    )
                elif local_side and methods_sidedness in {"one-sided", "two-sided"} and local_side != methods_sidedness:
                    _add_violation(
                        line_no,
                        current_section,
                        "CONFLICTING_TEST_SIDEDNESS",
                        tm.group(1),
                        sent,
                        f"Test sidedness mismatch: sentence says '{local_side}', while Methods specifies '{methods_sidedness}'.",
                    )
                elif local_side is None and methods_sidedness is None:
                    _add_violation(
                        line_no,
                        current_section,
                        "MISSING_TEST_SIDEDNESS",
                        tm.group(1),
                        sent,
                        f"{tm.group(1)} p-value reported without declaring one-sided vs two-sided test.",
                    )

    if report.violations:
        report.verdict = "FAIL"
    elif report.sentences_checked == 0:
        report.verdict = "VACUOUS"
    else:
        report.verdict = "PASS"

    if audit_dir is not None:
        export_claim_lint_report(report, audit_dir)
    return report
