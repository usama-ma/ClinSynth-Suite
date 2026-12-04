"""Deterministic causal-language linter for cross-sectional and observational drafts.

Owns all pattern matching, safe-context filtering (quoted text, limitations /
causal disclaimers, background RCT citations, statistical idioms, References
sections), and audit CSV/JSON export. Optional associational rewrite suggestions
are delegated to ``WRITING_MODEL`` through the ``causal-language-linter`` pack.
"""

from __future__ import annotations

import csv
import inspect
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from meddraft_ai.core.safe_ops import TriStateVerdict
from meddraft_ai.core.skill_registry import resolve_prompt_path

_DISCLAIMER_RE = re.compile(
    r"\b(?:"
    r"cannot\s+(?:establish|infer|confirm|determine|prove)\s+causal(?:ity)?"
    r"|cannot\s+prove"
    r"|does\s+not\s+(?:prove|establish)"
    r"|no\s+causal(?:\s+relationship|\s+link|\s+inference)?"
    r"|not\s+causal"
    r"|non-?causal"
    r"|reverse\s+causal(?:ity)?"
    r"|precludes?\s+causal(?:ity|\s+inference)?"
    r"|unable\s+to\s+(?:determine|establish|infer)\s+causal(?:ity)?"
    r")\b",
    re.IGNORECASE,
)

_RCT_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"randomi[sz]ed(?:\s+controlled)?\s+trial"
    r"|randomi[sz]ed"
    r"|rcts?"
    r"|clinical\s+trial"
    r"|placebo-?controlled"
    r"|meta-analysis\s+of\s+randomi[sz]ed"
    r"|(?:prior|previous)\s+trial"
    r"|experimental\s+study"
    r"|in\s+vitro"
    r"|animal\s+model"
    r"|mendelian\s+randomi[sz]ation"
    r")\b",
    re.IGNORECASE,
)

_BENIGN_IDIOM_RE = re.compile(
    r"\b(?:"
    r"design\s+effect"
    r"|effect\s+sizes?"
    r"|effect\s+modifiers?"
    r"|effect\s+modification"
    r"|random[- ]effects?"
    r"|fixed[- ]effects?"
    r"|side\s+effects?"
    r"|adverse\s+effects?"
    r"|ceiling\s+effect"
    r"|floor\s+effect"
    r"|hawthorne\s+effect"
    r"|reduced\s+(?:model|sample|to)"
    r"|prevents?\s+multiple\s+entries"
    r"|to\s+prevent\s+(?:bias|confounding)"
    r"|results?\s+in\s+(?:table|figure|fig\.|this\s+study|our\s+study|section|appendix|supplementary)"
    r")\b",
    re.IGNORECASE,
)

_QUOTE_SPAN_RE = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d')
_REFERENCES_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(?:References|Bibliography)\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_H1_TITLE_RE = re.compile(r"^\s*#\s+(?!#)(.+?)\s*$")
_META_TITLE_RE = re.compile(r"^\s*Title\s*:\s*(.+?)\s*$", re.IGNORECASE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>")

_CAUSAL_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "CAUSAL_CAUSE",
        re.compile(r"\b(?:causes?|caused\s+by|causing|causally\s+linked)\b", re.IGNORECASE),
        "was associated with",
    ),
    (
        "CAUSAL_IMPROVE",
        re.compile(r"\b(?:improves?|improved|improving)\b", re.IGNORECASE),
        "was associated with better",
    ),
    (
        "CAUSAL_REDUCE",
        re.compile(
            r"\b(?:reduces?|reduced|reducing|decreases?|decreased|decreasing|lowers?|lowered|lowering)\b",
            re.IGNORECASE,
        ),
        "was associated with lower",
    ),
    (
        "CAUSAL_INCREASE_RISK",
        re.compile(
            r"\b(?:increases?|increased|increasing|elevates?|elevated|elevating)\s+"
            r"(?:the\s+)?(?:risk|likelihood|incidence|mortality)\s+(?:of|for)\b",
            re.IGNORECASE,
        ),
        "was associated with higher odds/prevalence of",
    ),
    (
        "CAUSAL_EFFECT_OF",
        re.compile(r"\b(?:the\s+)?(?:effects?|impacts?)\s+of\b", re.IGNORECASE),
        "the association between",
    ),
    (
        "CAUSAL_LEADS_TO",
        re.compile(r"\b(?:leads?|led|leading)\s+to\b", re.IGNORECASE),
        "was associated with",
    ),
    (
        "CAUSAL_RESULTS_IN",
        re.compile(r"\b(?:results?|resulted|resulting)\s+in\b", re.IGNORECASE),
        "was associated with",
    ),
    (
        "CAUSAL_PREVENTS",
        re.compile(r"\b(?:prevents?|prevented|preventing)\b", re.IGNORECASE),
        "was associated with a lower prevalence of",
    ),
    (
        "CAUSAL_PROVES",
        re.compile(r"\b(?:proves?|proved|proven|proving)\b", re.IGNORECASE),
        "is consistent with / suggests",
    ),
)

_TITLE_CAUSAL_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = _CAUSAL_RULES + (
    (
        "CAUSAL_TITLE",
        re.compile(
            r"\b(?:governs?|governed|governing|drives?|drove|driving|"
            r"determines?|determined|determining|dictates?|dictated|dictating)\b",
            re.IGNORECASE,
        ),
        "is associated with / correlates with",
    ),
)

CAUSAL_CSV_COLUMNS: tuple[str, ...] = (
    "finding_id",
    "line_number",
    "severity",
    "rule_code",
    "matched_phrase",
    "sentence",
    "suggested_replacement",
    "llm_rewrite",
    "human_verified",
    "human_override",
)


@dataclass
class CausalViolation:
    finding_id: str
    line_number: int
    sentence: str
    matched_phrase: str
    rule_code: str
    suggested_replacement: str
    severity: str = "error"
    llm_rewrite: str = ""
    human_verified: int = 0
    human_override: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalLintReport:
    study_type: str = "cross-sectional"
    total_sentences: int = 0
    skipped_safe_contexts: int = 0
    violations: list[CausalViolation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(v.severity == "error" for v in self.violations)

    @property
    def verdict(self) -> TriStateVerdict:
        if not self.passed:
            return "FAIL"
        if self.total_sentences == 0 and self.skipped_safe_contexts == 0 and not self.violations:
            return "VACUOUS"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_type": self.study_type,
            "verdict": self.verdict,
            "passed": self.passed,
            "total_sentences": self.total_sentences,
            "skipped_safe_contexts": self.skipped_safe_contexts,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"# Causal-Language Lint Report ({self.study_type}): {status}",
            "",
            f"- Sentences scanned: {self.total_sentences}",
            f"- Safe contexts skipped: {self.skipped_safe_contexts}",
            f"- Violations found: {len(self.violations)}",
            "",
        ]
        if not self.violations:
            lines.append("No ungrounded causal language detected.")
        else:
            for v in self.violations:
                lines.append(
                    f"- **[{v.finding_id} | L{v.line_number} | {v.rule_code}]** "
                    f"Matched `{v.matched_phrase}` -> prefer `{v.suggested_replacement}`\n"
                    f"  Sentence: {v.sentence}"
                )
                if v.llm_rewrite:
                    lines.append(f"  Suggested rewrite: {v.llm_rewrite}")
        return "\n".join(lines).strip() + "\n"


def _split_sentences(line: str) -> list[str]:
    placeholders = {
        "et al.": "et__AL__",
        "e.g.": "e__G__",
        "i.e.": "i__E__",
        "vs.": "vs__DOT__",
        "Fig.": "Fig__DOT__",
        "Dr.": "Dr__DOT__",
        "Prof.": "Prof__DOT__",
        "No.": "No__DOT__",
    }
    protected = line
    for orig, token in placeholders.items():
        protected = protected.replace(orig, token)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])", protected)
    results: list[str] = []
    for part in raw_parts:
        restored = part
        for orig, token in placeholders.items():
            restored = restored.replace(token, orig)
        cleaned = restored.strip()
        if cleaned:
            results.append(cleaned)
    return results


def _mask_quotes(text: str) -> tuple[str, bool]:
    had_quotes = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal had_quotes
        had_quotes = True
        return " " * len(match.group(0))

    return _QUOTE_SPAN_RE.sub(_repl, text), had_quotes


def _mask_benign_idioms(text: str) -> str:
    return _BENIGN_IDIOM_RE.sub(lambda m: " " * len(m.group(0)), text)


def _match_first_causal_rule(
    text: str,
    rules: tuple[tuple[str, re.Pattern[str], str], ...] = _CAUSAL_RULES,
) -> Optional[tuple[str, str, str]]:
    for rule_code, pattern, replacement in rules:
        match = pattern.search(text)
        if match:
            return rule_code, match.group(0), replacement
    return None


def suggest_associational_rewrites(
    report: CausalLintReport,
    llm_client: Any = None,
) -> CausalLintReport:
    """Ask ``WRITING_MODEL`` for associational rewrites of deterministically flagged sentences."""
    if not report.violations:
        return report
    if llm_client is None:
        from meddraft_ai.core.llm_client import LLMClient

        llm_client = LLMClient(default_stage="writing")

    prompt_path = resolve_prompt_path("causal-language-linter")
    sys_prompt = (
        prompt_path.read_text(encoding="utf-8")
        if prompt_path is not None
        else "Rewrite each flagged sentence using associational wording only, preserving every number and citation."
    )
    payload = [
        {
            "finding_id": v.finding_id,
            "original": v.sentence,
            "matched_phrase": v.matched_phrase,
            "suggested_replacement": v.suggested_replacement,
        }
        for v in report.violations
    ]
    user_prompt = (
        "Return a JSON array matching [{\"finding_id\": ..., \"original\": ..., \"suggestion\": ...}] "
        "for these flagged sentences:\n" + json.dumps(payload, indent=2, ensure_ascii=False)
    )
    query_fn = llm_client.query
    sig = inspect.signature(query_fn)
    if "stage" in sig.parameters:
        raw = query_fn(sys_prompt, user_prompt, stage="writing")
    else:
        raw = query_fn(sys_prompt, user_prompt)

    cleaned = str(raw or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        items = json.loads(cleaned)
    except json.JSONDecodeError:
        return report

    if isinstance(items, dict):
        items = items.get("rewrites") or items.get("items") or []
    if not isinstance(items, list):
        return report

    by_id = {v.finding_id: v for v in report.violations}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        fid = str(entry.get("finding_id") or "").strip()
        sug = str(entry.get("suggestion") or entry.get("rewrite") or "").strip()
        if fid in by_id and sug:
            by_id[fid].llm_rewrite = sug
    return report


def export_causal_lint_report(
    report: CausalLintReport,
    audit_dir: Path | str,
) -> tuple[Path, Path]:
    """Write ``causal_lint_report.json`` and ``causal_lint_report.csv`` under ``audit_dir``."""
    out_dir = Path(audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "causal_lint_report.json"
    csv_path = out_dir / "causal_lint_report.csv"

    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CAUSAL_CSV_COLUMNS))
        writer.writeheader()
        for v in report.violations:
            row = v.to_dict()
            writer.writerow({col: row.get(col, "") for col in CAUSAL_CSV_COLUMNS})
    return json_path, csv_path


def lint_causal_language(
    draft_text: str,
    study_type: str = "cross-sectional",
    *,
    suggest_rewrites: bool = False,
    llm_client: Any = None,
    audit_dir: Optional[Path | str] = None,
) -> CausalLintReport:
    """Scan an observational/cross-sectional draft for accidental causal claims."""
    report = CausalLintReport(study_type=study_type)
    in_references = False
    finding_idx = 0

    for line_no, raw_line in enumerate((draft_text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if _REFERENCES_HEADING_RE.match(line):
            in_references = True
            report.skipped_safe_contexts += 1
            continue
        if in_references:
            report.skipped_safe_contexts += 1
            continue
        title_match = _H1_TITLE_RE.match(line) or _META_TITLE_RE.match(line)
        if title_match:
            title_txt = title_match.group(1).strip()
            unquoted_t, _ = _mask_quotes(title_txt)
            if not _DISCLAIMER_RE.search(title_txt) and not _RCT_CONTEXT_RE.search(title_txt):
                matched_t = _match_first_causal_rule(
                    _mask_benign_idioms(unquoted_t),
                    rules=_TITLE_CAUSAL_RULES,
                )
                if matched_t is not None:
                    finding_idx += 1
                    _rc, matched_phrase, replacement = matched_t
                    report.violations.append(
                        CausalViolation(
                            finding_id=f"CL-{finding_idx:03d}",
                            line_number=line_no,
                            sentence=title_txt,
                            matched_phrase=matched_phrase,
                            rule_code="CAUSAL_TITLE",
                            suggested_replacement=replacement,
                        )
                    )
            continue
        if _HEADING_RE.match(line):
            continue
        if _BLOCKQUOTE_RE.match(line):
            report.skipped_safe_contexts += 1
            continue

        for sentence in _split_sentences(line):
            report.total_sentences += 1
            unquoted, had_quotes = _mask_quotes(sentence)
            if _DISCLAIMER_RE.search(sentence):
                report.skipped_safe_contexts += 1
                continue
            if _RCT_CONTEXT_RE.search(sentence):
                report.skipped_safe_contexts += 1
                continue

            scrubbed = _mask_benign_idioms(unquoted)
            matched = _match_first_causal_rule(scrubbed)
            if matched is None:
                # Track quotes or benign idioms that avoided false positives.
                if had_quotes and _match_first_causal_rule(_mask_benign_idioms(sentence)) is not None:
                    report.skipped_safe_contexts += 1
                elif _BENIGN_IDIOM_RE.search(unquoted) and _match_first_causal_rule(unquoted) is not None:
                    report.skipped_safe_contexts += 1
                continue

            finding_idx += 1
            rule_code, matched_phrase, replacement = matched
            report.violations.append(
                CausalViolation(
                    finding_id=f"CL-{finding_idx:03d}",
                    line_number=line_no,
                    sentence=sentence,
                    matched_phrase=matched_phrase,
                    rule_code=rule_code,
                    suggested_replacement=replacement,
                )
            )

    if suggest_rewrites and report.violations:
        suggest_associational_rewrites(report, llm_client=llm_client)
    if audit_dir is not None:
        export_causal_lint_report(report, audit_dir)
    return report
