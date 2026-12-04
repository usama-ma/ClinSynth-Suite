"""Universal post-humanization numeric & key-fact fidelity gate across all 6 study formats.

Verifies quantitative tokens, labeled sample sizes (``N = X`` / ``n = X``),
GRADE certainty alignment, Umbrella CCA overlap percentages, ``thesis_state.json``
continuity, and observational regression reference-category integrity against
locked ``meta/*.json`` and project source artifacts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text
from meddraft_ai.core.sr_discussion import (
    _YEAR,
    _normalise_number,
)
from meddraft_ai.core.study_router import StudyRouter, StudySpec, normalize_study_type
from meddraft_ai.core.thesis_state import ThesisStateManager
from meddraft_ai.synthesis.observational_stats import detect_reference_flips

_UNIVERSAL_QUANTITY = re.compile(
    r"(?<![\w.])[-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?\s?%?(?![\w]|\.\d)"
)
_DOI_CLEAN_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", re.IGNORECASE)
_PMID_CLEAN_RE = re.compile(r"\bPMID[:\s]*\d+\b", re.IGNORECASE)
_PMCID_CLEAN_RE = re.compile(r"\bPMC\d+\b", re.IGNORECASE)
_NCT_CLEAN_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_URL_CLEAN_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PANDOC_CITEKEY_RE = re.compile(r"\[[^\]]*@[A-Za-z0-9_:-]+[^\]]*\]")
_INLINE_CITEKEY_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z][A-Za-z0-9_:-]*\b")
_SAMPLE_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d+)\b")

_GRADE_ASSERTION_RE = re.compile(
    r"(?:\bGRADE\b[^.\n]{0,80}\b(?:high|moderate|low|very low)\b|\b(?:high|moderate|low|very low)\s+certainty\s+(?:of\s+)?evidence\b)",
    re.IGNORECASE,
)
_GRADE_CERTAINTY_RE = re.compile(r"\b(very low|moderate|high|low)\s+certainty\b", re.IGNORECASE)
_CCA_MENTION_RE = re.compile(r"\b(?:CCA|Corrected Covered Area)\b[^.\n]{0,50}?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)

_IGNORED_FILENAMES = frozenset(
    {
        "reference_verification_report.json",
        "universal_fidelity_report.json",
        "quality_gate_report.json",
        "causal_lint_report.json",
        "claim_lint_report.json",
        "manuscript_integrity_report.json",
        "sr_discussion_audit.json",
        "sr_discussion_fidelity.json",
    }
)


@dataclass
class UniversalFidelityReport:
    study_type: str = "systematic"
    sources_checked: list[str] = field(default_factory=list)
    draft_token_count: int = 0
    source_token_count: int = 0
    matched_tokens: list[str] = field(default_factory=list)
    unmatched_tokens: list[dict[str, str]] = field(default_factory=list)
    key_fact_violations: list[dict[str, str]] = field(default_factory=list)
    reference_flips: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not (self.unmatched_tokens or self.key_fact_violations or self.reference_flips)

    @property
    def verdict(self) -> TriStateVerdict:
        if not self.passed:
            return "FAIL"
        if self.draft_token_count == 0 or self.source_token_count == 0:
            return "VACUOUS"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_type": self.study_type,
            "verdict": self.verdict,
            "passed": self.passed,
            "sources_checked": list(self.sources_checked),
            "draft_token_count": self.draft_token_count,
            "source_token_count": self.source_token_count,
            "matched_tokens": list(self.matched_tokens),
            "unmatched_tokens": list(self.unmatched_tokens),
            "key_fact_violations": list(self.key_fact_violations),
            "reference_flips": list(self.reference_flips),
        }

    def to_markdown(self) -> str:
        status = self.verdict
        lines = [
            f"# Universal Fidelity Report ({self.study_type}): {status}",
            "",
            f"- Verdict: {self.verdict}",
            f"- Sources checked: {len(self.sources_checked)}",
            f"- Draft quantitative tokens: {self.draft_token_count}",
            f"- Locked source tokens: {self.source_token_count}",
            f"- Unmatched numeric tokens: {len(self.unmatched_tokens)}",
            f"- Key-fact violations: {len(self.key_fact_violations)}",
            f"- Reference-category flips: {len(self.reference_flips)}",
            "",
        ]
        if self.unmatched_tokens:
            lines.append("## Unmatched quantitative tokens")
            for item in self.unmatched_tokens:
                lines.append(f"- `{item['value']}` — _{item['context']}_")
            lines.append("")
        if self.key_fact_violations:
            lines.append("## Key-fact violations")
            for v in self.key_fact_violations:
                lines.append(f"- **[{v.get('code')}]** {v.get('message')}")
            lines.append("")
        if self.reference_flips:
            lines.append("## Suspected reference-category flips")
            for f in self.reference_flips:
                lines.append(
                    f"- `{f.get('variable')}` ({f.get('level')} vs {f.get('reference')}): "
                    f"supplied {f.get('supplied_estimate')}, found reciprocal {f.get('reciprocal_found')}"
                )
        return "\n".join(lines).strip() + "\n"


def _scrub_identifiers(text: str) -> str:
    cleaned = _URL_CLEAN_RE.sub(" ", text or "")
    cleaned = _DOI_CLEAN_RE.sub(" ", cleaned)
    cleaned = _PMID_CLEAN_RE.sub(" ", cleaned)
    cleaned = _PMCID_CLEAN_RE.sub(" ", cleaned)
    cleaned = _NCT_CLEAN_RE.sub(" ", cleaned)
    cleaned = _PANDOC_CITEKEY_RE.sub(" ", cleaned)
    cleaned = _INLINE_CITEKEY_RE.sub(" ", cleaned)
    return normalize_scientific_text(cleaned)


def _to_decimal(raw: str) -> Optional[Decimal]:
    norm = _normalise_number(raw).lstrip("-")
    if not norm:
        return None
    if norm.startswith("."):
        norm = "0" + norm
    try:
        dec = Decimal(norm)
        if not dec.is_finite():
            return None
        return abs(dec)
    except InvalidOperation:
        return None


def _extract_quant_tokens(text: str) -> list[tuple[str, Decimal, int, int]]:
    tokens: list[tuple[str, Decimal, int, int]] = []
    for match in _UNIVERSAL_QUANTITY.finditer(text or ""):
        raw = match.group(0)
        tail = (text or "")[match.end() : match.end() + 14]
        if re.match(r"\s*(CI\b|confidence\b)", tail, re.IGNORECASE):
            continue
        norm = _normalise_number(raw)
        if not norm or _YEAR.match(norm):
            continue
        digits = norm.lstrip("-")
        if not ("." in norm or "%" in raw or "e" in norm.lower() or len(digits) >= 3):
            continue
        dec = _to_decimal(norm)
        if dec is not None:
            tokens.append((norm, dec, match.start(), match.end()))
    return tokens


def _add_source_number(value: Any, target: set[Decimal], key_hint: str = "") -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        try:
            dec = abs(Decimal(str(value)))
            target.add(dec)
            key_low = (key_hint or "").lower()
            if 0 < float(value) <= 1.0 and any(k in key_low for k in ("cca", "proportion", "rate")):
                target.add(abs((Decimal(str(value)) * Decimal("100")).quantize(Decimal("0.01"))))
            if 0 <= float(value) < 0.001 and "p" in key_low:
                target.add(Decimal("0.001"))
        except InvalidOperation:
            return
    elif isinstance(value, str):
        norm_str = _scrub_identifiers(value)
        for _norm, dec, _s, _e in _extract_quant_tokens(norm_str):
            target.add(dec)
        for nmatch in _SAMPLE_N_RE.finditer(norm_str):
            dec = _to_decimal(nmatch.group(1))
            if dec is not None:
                target.add(dec)


def _harvest_json_numbers(obj: Any, target: set[Decimal], key_hint: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _harvest_json_numbers(v, target, key_hint=str(k))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _harvest_json_numbers(item, target, key_hint=key_hint)
    else:
        _add_source_number(obj, target, key_hint=key_hint)


def _harvest_text_numbers(text: str, target: set[Decimal]) -> None:
    scrubbed = _scrub_identifiers(text)
    for _norm, dec, _s, _e in _extract_quant_tokens(scrubbed):
        target.add(dec)
    for match in _SAMPLE_N_RE.finditer(scrubbed):
        dec = _to_decimal(match.group(1))
        if dec is not None:
            target.add(dec)


def _extract_draft_tokens(draft_text: str) -> list[tuple[str, Decimal, int, int]]:
    scrubbed = _scrub_identifiers(draft_text)
    tokens = _extract_quant_tokens(scrubbed)
    seen_spans = {(s, e) for _norm, _dec, s, e in tokens}

    for match in _SAMPLE_N_RE.finditer(scrubbed):
        val = match.group(1)
        span = (match.start(1), match.end(1))
        if any(s <= span[0] and span[1] <= e for s, e in seen_spans):
            continue
        dec = _to_decimal(val)
        if dec is not None:
            tokens.append((val, dec, match.start(), match.end()))

    return tokens


def _discover_source_files(
    project_dir: Path,
    exclude_resolved: set[Path],
) -> list[Path]:
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if any(rp == ex or ex in rp.parents for ex in exclude_resolved):
            return
        if rp in seen or not p.is_file():
            return
        if p.name.lower() in _IGNORED_FILENAMES or p.name.endswith("_manuscript.md"):
            return
        seen.add(rp)
        discovered.append(p)

    meta_dir = project_dir / "meta"
    if meta_dir.is_dir():
        for p in sorted(meta_dir.glob("*")):
            if p.suffix.lower() in {".json", ".md", ".csv", ".tsv", ".txt"}:
                _add(p)

    for root_file in ("thesis_state.json", "study_spec.json"):
        _add(project_dir / root_file)

    audit_dir = project_dir / "audit_exports"
    if audit_dir.is_dir():
        for p in sorted(audit_dir.glob("06_*.csv")):
            _add(p)

    for p in sorted(project_dir.rglob("*")):
        if not p.is_file():
            continue
        if "audit_exports" in p.parts:
            continue
        if p.suffix.lower() in {".json", ".md", ".csv", ".tsv", ".txt"}:
            _add(p)

    return discovered


def verify_universal_fidelity(
    draft_text: str,
    *,
    project_dir: Optional[Path | str] = None,
    study_type: Optional[str] = None,
    extra_sources: Optional[Iterable[Path | str]] = None,
    stats_json: Optional[Mapping[str, Any]] = None,
    exclude_paths: Optional[Iterable[Path | str]] = None,
) -> UniversalFidelityReport:
    """Run numeric fidelity and structured key-fact checks across all 6 study formats."""
    proj = Path(project_dir) if project_dir is not None else None
    resolved_type = study_type
    if resolved_type is None and proj is not None and (proj / "study_spec.json").is_file():
        resolved_type = StudyRouter.from_project_dir(proj).spec.study_type
    norm_type = normalize_study_type(resolved_type or "systematic")

    report = UniversalFidelityReport(study_type=norm_type)
    excluded = {Path(p).resolve() for p in (exclude_paths or [])}

    source_decimals: set[Decimal] = set()
    loaded_json_docs: list[tuple[str, Any]] = []

    candidate_files: list[Path] = []
    if proj is not None and proj.is_dir():
        candidate_files.extend(_discover_source_files(proj, excluded))

    for src in extra_sources or []:
        sp = Path(src)
        if sp.is_file():
            if sp.resolve() not in excluded and sp not in candidate_files:
                candidate_files.append(sp)
        elif sp.is_dir():
            for child in sorted(sp.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".json", ".md", ".csv", ".tsv", ".txt"}:
                    if child.resolve() not in excluded and child not in candidate_files:
                        candidate_files.append(child)
        elif isinstance(src, str) and not sp.exists():
            # Allow raw inline evidence text strings when passed directly.
            _harvest_text_numbers(src, source_decimals)
            report.sources_checked.append("<inline_text>")

    for fpath in candidate_files:
        report.sources_checked.append(str(fpath))
        if fpath.suffix.lower() == ".json":
            try:
                parsed = json.loads(fpath.read_text(encoding="utf-8-sig"))
                loaded_json_docs.append((fpath.name, parsed))
                _harvest_json_numbers(parsed, source_decimals)
                continue
            except Exception:
                pass
        try:
            txt = fpath.read_text(encoding="utf-8", errors="replace")
            _harvest_text_numbers(txt, source_decimals)
        except OSError:
            continue

    if stats_json is not None:
        report.sources_checked.append("<stats_json>")
        loaded_json_docs.append(("stats_json", stats_json))
        _harvest_json_numbers(stats_json, source_decimals)

    report.source_token_count = len(source_decimals)

    # Layer 1: numeric tokens + explicit N= checks
    draft_tokens = _extract_draft_tokens(draft_text or "")
    scrubbed_draft = _scrub_identifiers(draft_text or "")
    seen_draft: set[Decimal] = set()
    for raw_norm, dec, start, end in draft_tokens:
        report.draft_token_count += 1
        if dec in seen_draft:
            continue
        seen_draft.add(dec)
        if dec in source_decimals:
            report.matched_tokens.append(raw_norm)
        else:
            ctx = " ".join(scrubbed_draft[max(0, start - 50) : end + 50].split())
            report.unmatched_tokens.append({"value": raw_norm, "context": ctx})

    # Layer 2a: thesis_state.json consistency
    if proj is not None and (proj / "thesis_state.json").is_file():
        mgr = ThesisStateManager(proj)
        for warn in mgr.check_consistency("draft", draft_text or ""):
            report.key_fact_violations.append({"code": "THESIS_STATE_DRIFT", "message": warn})

    # Layer 2b: GRADE design gate + certainty match against meta/grade_evidence_profile.json
    allows_grade = StudyRouter(StudySpec(study_type=norm_type)).allows_grade()
    if not allows_grade and _GRADE_ASSERTION_RE.search(draft_text or ""):
        report.key_fact_violations.append(
            {
                "code": "GRADE_DISALLOWED_BY_DESIGN",
                "message": f"Study type '{norm_type}' blocks GRADE certainty language.",
            }
        )

    for fname, payload in loaded_json_docs:
        if "grade" in fname.lower():
            profiles = payload if isinstance(payload, list) else payload.get("profiles") or payload.get("outcomes") or []
            if isinstance(profiles, list):
                for entry in profiles:
                    if not isinstance(entry, Mapping):
                        continue
                    outcome = str(entry.get("outcome") or "").strip()
                    expected_cert = str(entry.get("certainty") or "").strip().lower()
                    if not outcome or not expected_cert:
                        continue
                    for omatch in re.finditer(re.escape(outcome), draft_text or "", re.IGNORECASE):
                        window = (draft_text or "")[max(0, omatch.start() - 40) : omatch.end() + 120]
                        cm = _GRADE_CERTAINTY_RE.search(window)
                        if cm and cm.group(1).strip().lower() != expected_cert:
                            report.key_fact_violations.append(
                                {
                                    "code": "GRADE_CERTAINTY_MISMATCH",
                                    "message": (
                                        f"Outcome '{outcome}' locked at '{expected_cert}' certainty, "
                                        f"but draft stated '{cm.group(1).strip()}' certainty."
                                    ),
                                }
                            )
                            break

        # Layer 2c: Umbrella CCA overlap percentage check
        if "overlap_cca" in fname.lower() and isinstance(payload, Mapping):
            locked_pcts: list[float] = []
            if payload.get("overall_cca_percent") is not None:
                locked_pcts.append(float(payload["overall_cca_percent"]))
            for pair in payload.get("pairwise") or []:
                if isinstance(pair, Mapping) and pair.get("cca_percent") is not None:
                    locked_pcts.append(float(pair["cca_percent"]))
            if locked_pcts:
                for cm in _CCA_MENTION_RE.finditer(draft_text or ""):
                    found_pct = float(cm.group(1))
                    if not any(abs(found_pct - lp) <= 0.05 for lp in locked_pcts):
                        report.key_fact_violations.append(
                            {
                                "code": "CCA_PERCENT_MISMATCH",
                                "message": (
                                    f"Reported CCA {found_pct}% does not match locked CCA values "
                                    f"({[round(x, 2) for x in locked_pcts]})."
                                ),
                            }
                        )

        # Layer 2d: Observational regression reference-category flip detection
        if isinstance(payload, Mapping) and payload.get("regressions"):
            flips = detect_reference_flips(draft_text or "", payload)
            report.reference_flips.extend(flips)

    return report


def export_fidelity_report(
    report: UniversalFidelityReport,
    out_path: Path | str,
) -> Path:
    """Persist ``UniversalFidelityReport`` to JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target
