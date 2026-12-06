"""Phase 5D Guardrails 7, 8, and 9: Read-Depth & Corpus Hygiene, Adversarial Audit Triage, and Forensic Governance."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import requests

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text

_SENTENCE_END_PUNCT = (".", "!", "?", ".”", ".”", "’", ".)", ".]", "```", "---", "***", "}", "]")
_DANGLING_END_PUNCT = (",", ";", ":", "(", "[", "—", "–", "-")
_STOPWORD_DANGLING_RE = re.compile(
    r"\b(?:the|a|an|of|in|to|for|with|and|or|but|that|which|who|whom|whose|was|were|is|are|be|been|"
    r"by|from|as|at|on|into|onto|upon|through|during|between|among|against|despite|although|because|"
    r"since|while|whereas|showed|demonstrated|indicated|suggested|reported|found|observed)\s*$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>()\"'`]+", re.IGNORECASE)
_PLACEHOLDER_HOSTS = {"example.com", "example.org", "example.net", "localhost", "127.0.0.1", "0.0.0.0"}
_UNACCESSIBLE_DISMISSAL_STATUSES = {
    "MISSING",
    "NONEXISTENT",
    "NON_EXISTENT",
    "NOT_FOUND",
    "FABRICATED",
    "DOES_NOT_EXIST",
    "HALLUCINATED",
}
_EDIT_OR_ERROR_STATUSES = {
    "CONFIRMED_ERROR",
    "ERROR",
    "UNSUPPORTED",
    "CONTRADICTED",
    "FABRICATED",
    "NEEDS_EDIT",
    "NEEDS_FIX",
    "EDIT",
    "FIX",
}
_CONFIRMED_ERROR_STATUSES = {
    "CONFIRMED_ERROR",
    "ERROR",
    "FABRICATED",
    "UNSUPPORTED",
    "CONTRADICTED",
}
_NEGATIVE_CLAIM_STATUSES = {
    "NOT_FOUND",
    "ABSENT",
    "NOT_REPORTED",
    "NO_EVIDENCE",
    "NEGATIVE",
}


def _norm_path(path: str | Path) -> str:
    return Path(path).as_posix()


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_scientific_text(text or "")).strip()


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip(".,;:!?)\"'`]")
    m = re.match(r"^(https?://)([^/]+)(.*)$", cleaned, re.IGNORECASE)
    if not m:
        return cleaned
    scheme = m.group(1).lower()
    host = m.group(2).lower()
    rest = m.group(3).rstrip("/")
    return f"{scheme}{host}{rest}"


def _extract_host(url: str) -> str:
    m = re.match(r"^https?://([^/:?#]+)", url.strip(), re.IGNORECASE)
    return m.group(1).lower() if m else ""


def _detect_trailing_mid_sentence_truncation(text: str, *, suffix: str = "") -> tuple[bool, str]:
    """Return ``(True, reason)`` if prose or markup visibly ends mid-sentence or unclosed."""
    ext = suffix.lower()
    if ext in {".csv", ".tsv"}:
        return False, ""

    stripped = (text or "").rstrip()
    if not stripped:
        return True, "File or text payload is empty."

    # Check unclosed fenced code blocks (only when triple backticks exist).
    if stripped.count("```") % 2 == 1:
        return True, "Unclosed fenced code block at end of file."

    # Check JSON structural completeness if file looks like JSON.
    if ext == ".json" or (stripped[0] in "[{" and "\n" in stripped and not stripped.startswith("[#")):
        try:
            json.loads(stripped)
            return False, ""
        except json.JSONDecodeError as exc:
            if ext == ".json" or stripped.startswith("{"):
                return True, f"Truncated or invalid JSON structure at EOF ({exc.msg})."

    lines = [ln.rstrip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return True, "No non-empty content lines found."
    last_line = lines[-1].strip()

    # Valid structural Markdown endings
    if re.match(r"^#{1,6}\s+\S+", last_line):
        return False, ""
    if last_line.endswith("|") and "|" in last_line[:-1]:
        return False, ""
    if last_line in {"---", "***", "___"} or last_line.endswith("-->"):
        return False, ""
    if last_line.startswith("```"):
        return False, ""

    if last_line.endswith("...") or last_line.endswith("…"):
        return True, "Text ends with ellipsis indicating truncated output."

    if last_line.endswith(_DANGLING_END_PUNCT) and not last_line.endswith(("---", "--")):
        return True, f"Prose ends with dangling delimiter '{last_line[-1]}'."

    if _STOPWORD_DANGLING_RE.search(last_line):
        return True, f"Prose ends abruptly on dangling word/clause: '{last_line[-40:]}'."

    # Multi-word prose line ending on bare alphanumeric without terminal sentence punctuation
    words = re.findall(r"[A-Za-z0-9\-']+", last_line)
    if (
        len(words) >= 4
        and not last_line.endswith(_SENTENCE_END_PUNCT)
        and re.search(r"[A-Za-z0-9]$", last_line)
    ):
        return True, f"Multi-word prose line terminates without ending punctuation: '{last_line[-50:]}'."

    return False, ""


# ---------------------------------------------------------------------------
# Guardrail 7: Read-Depth Enforcement & Corpus Hygiene
# ---------------------------------------------------------------------------


@dataclass
class FileReadRecord:
    """Tracks byte/char coverage and EOF truncation status for one inspected file."""

    path: str
    total_chars: int = 0
    total_bytes: int = 0
    ranges: list[tuple[int, int]] = field(default_factory=list)
    truncation_detected: bool = False
    truncation_reason: str = ""

    def merge_range(self, start: int, end: int) -> None:
        s = max(0, int(start))
        e = max(s, int(end))
        if e == s and self.total_chars > 0:
            return
        intervals = sorted([tuple(iv) for iv in self.ranges] + [(s, e)], key=lambda x: (x[0], x[1]))
        merged: list[tuple[int, int]] = []
        for cur_s, cur_e in intervals:
            if not merged or cur_s > merged[-1][1]:
                merged.append((cur_s, cur_e))
            else:
                prev_s, prev_e = merged[-1]
                merged[-1] = (prev_s, max(prev_e, cur_e))
        self.ranges = merged

    def covered_chars(self) -> int:
        return sum(max(0, e - s) for s, e in self.ranges)

    def is_complete(self) -> bool:
        if self.truncation_detected or self.total_chars <= 0:
            return False
        return len(self.ranges) == 1 and self.ranges[0][0] == 0 and self.ranges[0][1] >= self.total_chars

    def coverage_ratio(self) -> float:
        if self.total_chars <= 0:
            return 0.0
        return min(1.0, self.covered_chars() / float(self.total_chars))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_chars": self.total_chars,
            "total_bytes": self.total_bytes,
            "ranges": [[s, e] for s, e in self.ranges],
            "covered_chars": self.covered_chars(),
            "coverage_ratio": round(self.coverage_ratio(), 4),
            "truncation_detected": self.truncation_detected,
            "truncation_reason": self.truncation_reason,
            "is_complete": self.is_complete(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FileReadRecord":
        raw_ranges = data.get("ranges") or []
        parsed_ranges = [(int(r[0]), int(r[1])) for r in raw_ranges if len(r) >= 2]
        rec = cls(
            path=str(data.get("path", "")),
            total_chars=int(data.get("total_chars", 0) or 0),
            total_bytes=int(data.get("total_bytes", 0) or 0),
            ranges=[],
            truncation_detected=bool(data.get("truncation_detected", False)),
            truncation_reason=str(data.get("truncation_reason", "") or ""),
        )
        for s, e in parsed_ranges:
            rec.merge_range(s, e)
        return rec


class ReadDepthLog:
    """Enforces 100% file read coverage before allowing 'read in full' claims."""

    def __init__(self, records: Optional[Iterable[FileReadRecord]] = None) -> None:
        self._records: dict[str, FileReadRecord] = {}
        for rec in records or []:
            self._records[_norm_path(rec.path)] = rec

    @property
    def records(self) -> list[FileReadRecord]:
        return list(self._records.values())

    def get_record(self, path: str | Path) -> Optional[FileReadRecord]:
        return self._records.get(_norm_path(path))

    def record_read(
        self,
        path: str | Path,
        *,
        content: Optional[str] = None,
        total_chars: Optional[int] = None,
        total_bytes: Optional[int] = None,
        start: Optional[int] = None,
        end: Optional[int] = None,
        char_start: Optional[int] = None,
        char_end: Optional[int] = None,
        chunk_text: Optional[str] = None,
        check_truncation: bool = True,
    ) -> FileReadRecord:
        norm = _norm_path(path)
        s = char_start if char_start is not None else start
        e = char_end if char_end is not None else end

        disk_text: Optional[str] = None
        disk_bytes = 0
        p_obj = Path(path)
        if content is None and total_chars is None and p_obj.is_file():
            raw_b = p_obj.read_bytes()
            disk_bytes = len(raw_b)
            disk_text = raw_b.decode("utf-8-sig", errors="replace")

        effective_text = content if content is not None else disk_text
        if total_chars is None:
            if effective_text is not None:
                total_chars = len(effective_text)
            elif norm in self._records and self._records[norm].total_chars > 0:
                total_chars = self._records[norm].total_chars
            elif chunk_text is not None and s == 0 and e is None:
                total_chars = len(chunk_text)
            else:
                total_chars = 0

        if total_bytes is None:
            if disk_bytes > 0:
                total_bytes = disk_bytes
            elif effective_text is not None:
                total_bytes = len(effective_text.encode("utf-8"))
            elif norm in self._records:
                total_bytes = self._records[norm].total_bytes
            else:
                total_bytes = total_chars

        rec = self._records.get(norm)
        if rec is None:
            rec = FileReadRecord(path=norm, total_chars=total_chars, total_bytes=total_bytes)
            self._records[norm] = rec
        else:
            if total_chars > 0:
                rec.total_chars = max(rec.total_chars, total_chars)
            if total_bytes > 0:
                rec.total_bytes = max(rec.total_bytes, total_bytes)

        if s is None and e is None:
            if chunk_text is not None:
                s = 0
                e = len(chunk_text)
            elif rec.total_chars > 0:
                s = 0
                e = rec.total_chars
            else:
                s = 0
                e = 0
        else:
            s = 0 if s is None else int(s)
            if e is None:
                e = s + len(chunk_text) if chunk_text is not None else rec.total_chars
            else:
                e = int(e)

        rec.merge_range(s, e)

        tail_text = chunk_text if chunk_text is not None else effective_text
        reaches_eof = rec.total_chars > 0 and e >= rec.total_chars
        if check_truncation and tail_text is not None and (reaches_eof or content is not None):
            trunc, reason = _detect_trailing_mid_sentence_truncation(tail_text, suffix=p_obj.suffix)
            if trunc:
                rec.truncation_detected = True
                rec.truncation_reason = reason
            elif reaches_eof and rec.is_complete():
                rec.truncation_detected = False
                rec.truncation_reason = ""

        return rec

    def can_claim_read_in_full(self, path: str | Path) -> bool:
        rec = self._records.get(_norm_path(path))
        if rec is None:
            return False
        return rec.is_complete()

    def all_files_read_in_full(self, expected_files: Optional[Sequence[str | Path]] = None) -> bool:
        if expected_files is not None:
            targets = [_norm_path(p) for p in expected_files]
            if not targets:
                return False
            return all(self.can_claim_read_in_full(t) for t in targets)
        if not self._records:
            return False
        return all(rec.is_complete() for rec in self._records.values())

    def incomplete_files(self) -> list[str]:
        return [path for path, rec in self._records.items() if not rec.is_complete()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": {path: rec.to_dict() for path, rec in sorted(self._records.items())},
            "all_files_read_in_full": self.all_files_read_in_full(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReadDepthLog":
        raw_files = data.get("files") or data
        records: list[FileReadRecord] = []
        if isinstance(raw_files, Mapping):
            for path_key, payload in raw_files.items():
                if not isinstance(payload, Mapping):
                    continue
                item = dict(payload)
                item.setdefault("path", str(path_key))
                records.append(FileReadRecord.from_dict(item))
        return cls(records)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ReadDepthLog":
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls.from_dict(raw)


@dataclass
class CorpusHygieneFinding:
    finding_id: str
    code: str
    path: str
    related_path: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "code": self.code,
            "path": self.path,
            "related_path": self.related_path,
            "message": self.message,
        }


@dataclass
class CorpusHygieneReport:
    directory: str
    files_scanned: int = 0
    findings: list[CorpusHygieneFinding] = field(default_factory=list)
    verdict: TriStateVerdict = "PASS"

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "files_scanned": self.files_scanned,
            "verdict": self.verdict,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Corpus Hygiene Audit",
            f"- **Directory**: `{self.directory}`",
            f"- **Files scanned**: `{self.files_scanned}`",
            f"- **Verdict**: `{self.verdict}` ({len(self.findings)} finding(s))",
        ]
        for f in self.findings:
            rel = f" (related: `{f.related_path}`)" if f.related_path else ""
            lines.append(f"- `{f.finding_id}` [**{f.code}**] `{f.path}`{rel}: {f.message}")
        return "\n".join(lines)


def audit_corpus_hygiene(
    directory: str | Path,
    *,
    expected_topic_keywords: Sequence[str] = (),
    extensions: Sequence[str] = (".md", ".txt", ".csv", ".pdf"),
    min_topic_hits: int = 1,
) -> CorpusHygieneReport:
    """Detect byte-identical duplicates, case-only filename collisions, truncated outputs, and off-topic artifacts."""
    root = Path(directory)
    norm_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    report = CorpusHygieneReport(directory=str(root))
    if not root.exists():
        report.verdict = "VACUOUS"
        return report

    candidates = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file()
            and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts)
            and p.suffix.lower() in norm_exts
        ),
        key=lambda p: p.as_posix().lower(),
    )
    report.files_scanned = len(candidates)
    if not candidates:
        report.verdict = "VACUOUS"
        return report

    idx = 0

    def _add(code: str, path: str, message: str, related_path: str = "") -> None:
        nonlocal idx
        idx += 1
        report.findings.append(
            CorpusHygieneFinding(
                finding_id=f"CH-{idx:03d}",
                code=code,
                path=path,
                related_path=related_path,
                message=message,
            )
        )

    sha_seen: dict[str, Path] = {}
    lower_rel_seen: dict[str, Path] = {}
    kw_list = [k.strip().lower() for k in expected_topic_keywords if k and k.strip()]

    for p in candidates:
        rel_str = p.relative_to(root).as_posix()
        rel_low = rel_str.lower()
        if rel_low in lower_rel_seen:
            first = lower_rel_seen[rel_low].relative_to(root).as_posix()
            _add(
                "CASE_INSENSITIVE_NAME_COLLISION",
                rel_str,
                f"Filename '{rel_str}' differs only by case from '{first}'.",
                related_path=first,
            )
        else:
            lower_rel_seen[rel_low] = p

        raw_bytes = p.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in sha_seen:
            first = sha_seen[digest].relative_to(root).as_posix()
            _add(
                "DUPLICATE_FILE_CONTENT",
                rel_str,
                f"File content SHA-256 ({digest[:12]}) duplicates '{first}'.",
                related_path=first,
            )
        else:
            sha_seen[digest] = p

        if p.suffix.lower() in {".md", ".txt", ".csv"}:
            text = raw_bytes.decode("utf-8-sig", errors="replace")
            if p.suffix.lower() in {".md", ".txt"}:
                trunc, reason = _detect_trailing_mid_sentence_truncation(text, suffix=p.suffix)
                if trunc:
                    _add(
                        "TRUNCATED_OUTPUT_FILE",
                        rel_str,
                        f"Output artifact appears truncated: {reason}",
                    )
            if kw_list and text.strip():
                text_low = normalize_scientific_text(text).lower()
                hits = sum(1 for kw in kw_list if kw in text_low)
                needed = min(max(1, min_topic_hits), len(kw_list))
                if hits < needed:
                    _add(
                        "OFF_TOPIC_FILE",
                        rel_str,
                        f"File matched {hits}/{len(kw_list)} expected topic keyword(s) (minimum required: {needed}).",
                    )

    report.verdict = "FAIL" if report.findings else "PASS"
    return report


# ---------------------------------------------------------------------------
# Guardrail 8: Adversarial Audit Reply Triage, Prompt Batching & PubMed Check
# ---------------------------------------------------------------------------


@dataclass
class AuditReplyItem:
    item_id: str
    status: str
    action: str = ""
    proposed_edit: str = ""
    cited_quote: str = ""
    retrieved_text: str = ""
    is_negative_claim: bool = False
    expected_locators: list[str] = field(default_factory=list)
    checked_locators: list[str] = field(default_factory=list)
    negative_locator_covered: Optional[bool] = None
    source_url: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditReplyItem":
        return cls(
            item_id=str(data.get("item_id") or data.get("id") or "").strip(),
            status=str(data.get("status") or "").strip(),
            action=str(data.get("action") or "").strip(),
            proposed_edit=str(data.get("proposed_edit") or data.get("edit") or "").strip(),
            cited_quote=str(data.get("cited_quote") or data.get("quote") or "").strip(),
            retrieved_text=str(data.get("retrieved_text") or data.get("source_text") or "").strip(),
            is_negative_claim=bool(data.get("is_negative_claim", False)),
            expected_locators=[str(x) for x in (data.get("expected_locators") or [])],
            checked_locators=[str(x) for x in (data.get("checked_locators") or [])],
            negative_locator_covered=data.get("negative_locator_covered"),
            source_url=str(data.get("source_url") or "").strip(),
            notes=str(data.get("notes") or "").strip(),
        )


@dataclass
class AuditTriageFinding:
    finding_id: str
    code: str
    item_id: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "code": self.code,
            "item_id": self.item_id,
            "message": self.message,
        }


@dataclass
class AuditTriageReport:
    total_expected: int = 0
    total_received: int = 0
    dropped_ids: list[str] = field(default_factory=list)
    unexpected_ids: list[str] = field(default_factory=list)
    confirmed_count: int = 0
    confirmed_rate: float = 0.0
    findings: list[AuditTriageFinding] = field(default_factory=list)
    verdict: TriStateVerdict = "PASS"

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_expected": self.total_expected,
            "total_received": self.total_received,
            "dropped_ids": list(self.dropped_ids),
            "unexpected_ids": list(self.unexpected_ids),
            "confirmed_count": self.confirmed_count,
            "confirmed_rate": round(self.confirmed_rate, 4),
            "verdict": self.verdict,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Audit Reply Triage",
            f"- **Received / Expected**: `{self.total_received}` / `{self.total_expected}`",
            f"- **Confirmed Error Rate**: `{self.confirmed_rate:.1%}` (`{self.confirmed_count}/{self.total_received}`)",
            f"- **Verdict**: `{self.verdict}` ({len(self.findings)} finding(s))",
        ]
        for f in self.findings:
            lines.append(f"- `{f.finding_id}` [**{f.code}**] (`{f.item_id}`): {f.message}")
        return "\n".join(lines)


def triage_audit_replies(
    replies: Sequence[AuditReplyItem | Mapping[str, Any]],
    *,
    expected_ids: Optional[Sequence[str]] = None,
    retrieved_texts: Optional[Mapping[str, str]] = None,
    max_confirmed_rate: float = 0.85,
    min_items_for_rate_check: int = 4,
) -> AuditTriageReport:
    """Validate audit sub-agent replies against item schema, verbatim quotes, locator coverage, and confirmation base rates."""
    items = [r if isinstance(r, AuditReplyItem) else AuditReplyItem.from_dict(r) for r in replies]
    exp_list = [str(x).strip() for x in expected_ids] if expected_ids is not None else []
    report = AuditTriageReport(total_expected=len(exp_list), total_received=len(items))

    if not items and not exp_list:
        report.verdict = "VACUOUS"
        return report

    idx = 0

    def _add(code: str, item_id: str, message: str) -> None:
        nonlocal idx
        idx += 1
        report.findings.append(
            AuditTriageFinding(finding_id=f"AT-{idx:03d}", code=code, item_id=item_id, message=message)
        )

    seen_ids: set[str] = set()
    for pos, it in enumerate(items, start=1):
        label = it.item_id or f"row_{pos}"
        if not it.item_id or not it.status:
            _add("INVALID_REPLY_SCHEMA", label, "Audit reply must include non-empty item_id and status.")
        if it.item_id in seen_ids and it.item_id:
            _add("DUPLICATE_REPLY_ID", it.item_id, f"Duplicate reply for item_id '{it.item_id}'.")
        if it.item_id:
            seen_ids.add(it.item_id)

        st_up = it.status.upper()
        act_up = it.action.upper()
        needs_quote = (
            st_up in _EDIT_OR_ERROR_STATUSES
            or act_up in {"EDIT", "REPLACE", "DELETE", "REVISE", "FIX", "UPDATE"}
            or bool(it.proposed_edit)
        )
        if needs_quote:
            if not it.cited_quote:
                _add(
                    "MISSING_SOURCE_QUOTE_FOR_EDIT",
                    label,
                    f"Item '{label}' proposes fix/error confirmation without a verbatim source quote.",
                )
            else:
                backing = it.retrieved_text or (
                    (retrieved_texts or {}).get(it.item_id) or (retrieved_texts or {}).get("__all__") or ""
                )
                if backing and _collapse_ws(it.cited_quote).lower() not in _collapse_ws(backing).lower():
                    _add(
                        "QUOTE_NOT_IN_RETRIEVED_TEXT",
                        label,
                        f"Cited quote for '{label}' was not found verbatim in retrieved source text.",
                    )

        is_neg = it.is_negative_claim or st_up in _NEGATIVE_CLAIM_STATUSES or it.negative_locator_covered is not None
        if is_neg:
            if it.negative_locator_covered is False:
                _add(
                    "MISSING_NEGATIVE_LOCATOR_COVERAGE",
                    label,
                    f"Negative/not-found claim for '{label}' did not cover all required source locators.",
                )
            elif it.expected_locators:
                checked_set = {x.strip().lower() for x in it.checked_locators if x.strip()}
                missing_locs = [loc for loc in it.expected_locators if loc.strip().lower() not in checked_set]
                if missing_locs:
                    _add(
                        "MISSING_NEGATIVE_LOCATOR_COVERAGE",
                        label,
                        f"Negative claim '{label}' skipped locator(s): {', '.join(missing_locs)}.",
                    )

        if st_up in _CONFIRMED_ERROR_STATUSES:
            report.confirmed_count += 1

    if exp_list:
        exp_set = set(exp_list)
        report.dropped_ids = [eid for eid in exp_list if eid not in seen_ids]
        report.unexpected_ids = sorted(sid for sid in seen_ids if sid not in exp_set)
        for did in report.dropped_ids:
            _add("DROPPED_EXPECTED_ID", did, f"Expected audit item '{did}' was dropped from replies.")
        for uid in report.unexpected_ids:
            _add("UNEXPECTED_REPLY_ID", uid, f"Reply ID '{uid}' is outside the expected batch manifest.")

    if items:
        report.confirmed_rate = report.confirmed_count / float(len(items))
        if len(items) >= min_items_for_rate_check and report.confirmed_rate > max_confirmed_rate:
            _add(
                "SUSPICIOUS_AUDIT_CONFIRMATION_RATE",
                "BATCH",
                f"Confirmed-error rate {report.confirmed_rate:.1%} ({report.confirmed_count}/{len(items)}) exceeds sanity ceiling {max_confirmed_rate:.1%}; inspect for rubber-stamping.",
            )

    report.verdict = "FAIL" if report.findings else "PASS"
    return report


@dataclass
class PromptBatch:
    batch_index: int
    total_batches: int
    item_ids: list[str]
    header: str
    prompt_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "total_batches": self.total_batches,
            "item_count": len(self.item_ids),
            "item_ids": list(self.item_ids),
            "header": self.header,
            "prompt_text": self.prompt_text,
            "char_length": len(self.prompt_text),
        }


def split_prompt_batches(
    items: Sequence[Any],
    *,
    max_chars: int = 10000,
    max_citations: int = 30,
    id_getter: Optional[Callable[[Any], str]] = None,
    text_formatter: Optional[Callable[[Any], str]] = None,
) -> list[PromptBatch]:
    """Partition verification items into size- and citation-bounded prompt batches with explicit item manifests."""
    if max_chars <= 0 or max_citations <= 0:
        raise ValueError("max_chars and max_citations must be positive integers.")
    if not items:
        return []

    def _get_id(item: Any, idx: int) -> str:
        if id_getter is not None:
            return str(id_getter(item))
        if isinstance(item, Mapping):
            return str(item.get("id") or item.get("item_id") or item.get("claim_id") or f"item_{idx}")
        return str(getattr(item, "item_id", None) or getattr(item, "id", None) or f"item_{idx}")

    def _get_text(item: Any, iid: str) -> str:
        if text_formatter is not None:
            return str(text_formatter(item))
        if isinstance(item, Mapping):
            body = item.get("text") or item.get("claim") or json.dumps(item, ensure_ascii=False)
            return f"- [{iid}] {body}"
        return f"- [{iid}] {item}"

    prepared: list[tuple[str, str]] = []
    for pos, item in enumerate(items, start=1):
        iid = _get_id(item, pos)
        prepared.append((iid, _get_text(item, iid)))

    groups: list[list[tuple[str, str]]] = []
    cur_group: list[tuple[str, str]] = []
    cur_len = 0
    header_reserve = 140

    for iid, txt in prepared:
        block_len = len(txt) + 1
        would_exceed_count = len(cur_group) >= max_citations
        would_exceed_chars = bool(cur_group) and (header_reserve + cur_len + block_len > max_chars)
        if would_exceed_count or would_exceed_chars:
            groups.append(cur_group)
            cur_group = [(iid, txt)]
            cur_len = block_len
        else:
            cur_group.append((iid, txt))
            cur_len += block_len

    if cur_group:
        groups.append(cur_group)

    total = len(groups)
    batches: list[PromptBatch] = []
    for b_idx, grp in enumerate(groups, start=1):
        ids = [x[0] for x in grp]
        header = f"[BATCH {b_idx}/{total} | ITEMS={len(ids)} | IDS={','.join(ids)}]"
        body = "\n".join(x[1] for x in grp)
        batches.append(
            PromptBatch(
                batch_index=b_idx,
                total_batches=total,
                item_ids=ids,
                header=header,
                prompt_text=f"{header}\n{body}",
            )
        )
    return batches


_BATCH_HEADER_RE = re.compile(
    r"^\s*\[BATCH\s+(\d+)/(\d+)\s*\|\s*ITEMS=(\d+)\s*\|\s*IDS=([^\]]*)\]",
    re.IGNORECASE,
)


@dataclass
class BatchHeaderValidation:
    valid: bool
    declared_batch_index: Optional[int] = None
    declared_total_batches: Optional[int] = None
    declared_count: Optional[int] = None
    declared_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "declared_batch_index": self.declared_batch_index,
            "declared_total_batches": self.declared_total_batches,
            "declared_count": self.declared_count,
            "declared_ids": list(self.declared_ids),
            "errors": list(self.errors),
        }


def validate_prompt_batch_header(
    prompt_text: str,
    *,
    expected_ids: Optional[Sequence[str]] = None,
    expected_count: Optional[int] = None,
) -> BatchHeaderValidation:
    """Validate that a batch prompt starts with a well-formed manifest header matching expected item IDs."""
    m = _BATCH_HEADER_RE.match(prompt_text or "")
    if not m:
        return BatchHeaderValidation(
            valid=False,
            errors=["Missing or malformed '[BATCH i/N | ITEMS=k | IDS=...]' header."],
        )

    b_idx = int(m.group(1))
    b_total = int(m.group(2))
    declared_cnt = int(m.group(3))
    declared_ids = [tok.strip() for tok in m.group(4).split(",") if tok.strip()]
    errors: list[str] = []

    if b_total <= 0 or b_idx < 1 or b_idx > b_total:
        errors.append(f"Invalid batch position {b_idx}/{b_total}.")
    if declared_cnt != len(declared_ids):
        errors.append(f"Header ITEMS={declared_cnt} disagrees with {len(declared_ids)} listed ID(s).")
    if expected_count is not None and declared_cnt != expected_count:
        errors.append(f"Header ITEMS={declared_cnt} disagrees with expected_count={expected_count}.")
    if expected_ids is not None:
        exp = [str(x).strip() for x in expected_ids]
        missing = [x for x in exp if x not in declared_ids]
        extra = [x for x in declared_ids if x not in exp]
        if missing:
            errors.append(f"Header IDS missing expected item(s): {', '.join(missing)}.")
        if extra:
            errors.append(f"Header IDS contains unexpected item(s): {', '.join(extra)}.")

    return BatchHeaderValidation(
        valid=len(errors) == 0,
        declared_batch_index=b_idx,
        declared_total_batches=b_total,
        declared_count=declared_cnt,
        declared_ids=declared_ids,
        errors=errors,
    )


@dataclass
class PubMedCrossCheckItem:
    ref_id: str
    query: str
    status: str  # INDEXED_IN_PUBMED | NOT_INDEXED_IN_PUBMED | LOOKUP_ERROR
    pmids: list[str] = field(default_factory=list)
    claimed_status: str = ""
    false_negative_dismissal: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "query": self.query,
            "status": self.status,
            "pmids": list(self.pmids),
            "claimed_status": self.claimed_status,
            "false_negative_dismissal": self.false_negative_dismissal,
            "error": self.error,
        }


@dataclass
class PubMedCrossCheckReport:
    results: list[PubMedCrossCheckItem] = field(default_factory=list)
    verdict: TriStateVerdict = "PASS"

    @property
    def indexed_ids(self) -> list[str]:
        return [r.ref_id for r in self.results if r.status == "INDEXED_IN_PUBMED"]

    @property
    def not_indexed_ids(self) -> list[str]:
        return [r.ref_id for r in self.results if r.status == "NOT_INDEXED_IN_PUBMED"]

    @property
    def lookup_error_ids(self) -> list[str]:
        return [r.ref_id for r in self.results if r.status == "LOOKUP_ERROR"]

    @property
    def false_negative_ids(self) -> list[str]:
        return [r.ref_id for r in self.results if r.false_negative_dismissal]

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "indexed_ids": self.indexed_ids,
            "not_indexed_ids": self.not_indexed_ids,
            "lookup_error_ids": self.lookup_error_ids,
            "false_negative_ids": self.false_negative_ids,
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown(self) -> str:
        lines = [
            "## PubMed Cross-Check of Unaccessible References",
            f"- **Checked**: `{len(self.results)}`",
            f"- **Indexed in PubMed**: `{len(self.indexed_ids)}`",
            f"- **Not Indexed**: `{len(self.not_indexed_ids)}`",
            f"- **Lookup Errors**: `{len(self.lookup_error_ids)}`",
            f"- **Verdict**: `{self.verdict}`",
        ]
        for r in self.results:
            flag = " [FALSE-NEGATIVE DISMISSAL]" if r.false_negative_dismissal else ""
            pm = f" PMID(s): {', '.join(r.pmids)}" if r.pmids else ""
            err = f" Error: {r.error}" if r.error else ""
            lines.append(f"- `{r.ref_id}` -> **{r.status}**{flag}{pm}{err}")
        return "\n".join(lines)


def _default_pubmed_fetcher(query: str, *, email: str = "", timeout: float = 10.0) -> list[str]:
    params: dict[str, str] = {
        "db": "pubmed",
        "retmode": "json",
        "retmax": "5",
        "term": query,
    }
    if email:
        params["email"] = email
    resp = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params=params,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    return [str(p) for p in ((payload.get("esearchresult") or {}).get("idlist") or [])]


def verify_unaccessible_refs_against_pubmed(
    refs: Sequence[Mapping[str, Any] | str],
    *,
    fetcher: Optional[Callable[[str], Any]] = None,
    email: str = "",
    timeout: float = 10.0,
) -> PubMedCrossCheckReport:
    """Cross-check inaccessible/paywalled references in PubMed before allowing 'nonexistent' classification."""
    if not refs:
        return PubMedCrossCheckReport(verdict="VACUOUS")

    run_fetch = fetcher if fetcher is not None else (lambda q: _default_pubmed_fetcher(q, email=email, timeout=timeout))
    results: list[PubMedCrossCheckItem] = []

    for pos, raw in enumerate(refs, start=1):
        if isinstance(raw, str):
            ref_id = f"ref_{pos}"
            query = raw.strip()
            claimed = ""
        else:
            ref_id = str(raw.get("ref_id") or raw.get("id") or f"ref_{pos}").strip()
            claimed = str(raw.get("claimed_status") or raw.get("status") or "").strip()
            pmid = str(raw.get("pmid") or "").strip()
            doi = str(raw.get("doi") or "").strip()
            title = str(raw.get("title") or "").strip()
            author = str(raw.get("author") or raw.get("first_author") or "").strip()
            if pmid:
                query = f"{pmid}[PMID]"
            elif doi:
                query = f"{doi}[DOI]"
            elif title and author:
                query = f"{title}[Title] AND {author}[Author]"
            elif title:
                query = f"{title}[Title]"
            else:
                query = str(raw.get("citation") or raw.get("raw") or ref_id).strip()

        claimed_missing = claimed.upper() in _UNACCESSIBLE_DISMISSAL_STATUSES or (
            isinstance(raw, Mapping) and bool(raw.get("claimed_nonexistent", False))
        )

        try:
            res = run_fetch(query)
            pmids: list[str] = []
            found = False
            if isinstance(res, bool):
                found = res
            elif isinstance(res, Mapping):
                raw_ids = res.get("pmids") or (res.get("esearchresult") or {}).get("idlist") or []
                pmids = [str(p) for p in raw_ids]
                cnt = int(res.get("count", len(pmids)) or 0)
                found = bool(res.get("found", False)) or len(pmids) > 0 or cnt > 0
            elif isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
                pmids = [str(p) for p in res]
                found = len(pmids) > 0
            elif isinstance(res, int):
                found = res > 0

            if found:
                results.append(
                    PubMedCrossCheckItem(
                        ref_id=ref_id,
                        query=query,
                        status="INDEXED_IN_PUBMED",
                        pmids=pmids,
                        claimed_status=claimed,
                        false_negative_dismissal=claimed_missing,
                    )
                )
            else:
                results.append(
                    PubMedCrossCheckItem(
                        ref_id=ref_id,
                        query=query,
                        status="NOT_INDEXED_IN_PUBMED",
                        pmids=[],
                        claimed_status=claimed,
                        false_negative_dismissal=False,
                    )
                )
        except Exception as exc:
            results.append(
                PubMedCrossCheckItem(
                    ref_id=ref_id,
                    query=query,
                    status="LOOKUP_ERROR",
                    claimed_status=claimed,
                    error=str(exc),
                )
            )

    any_fail = any(r.false_negative_dismissal or r.status == "LOOKUP_ERROR" for r in results)
    return PubMedCrossCheckReport(results=results, verdict="FAIL" if any_fail else "PASS")


# ---------------------------------------------------------------------------
# Guardrail 9: Governance, Persistence, Instruction Registry & URL Provenance
# ---------------------------------------------------------------------------


@dataclass
class InstructionRule:
    rule_id: str
    scope: str
    text: str
    rule_type: str = "constraint"
    max_words: Optional[int] = None
    min_words: Optional[int] = None
    authority: str = "user"
    verified_by_user: bool = True
    source: str = ""
    active: bool = True
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "scope": self.scope,
            "text": self.text,
            "rule_type": self.rule_type,
            "max_words": self.max_words,
            "min_words": self.min_words,
            "authority": self.authority,
            "verified_by_user": self.verified_by_user,
            "source": self.source,
            "active": self.active,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstructionRule":
        return cls(
            rule_id=str(data.get("rule_id", "")),
            scope=str(data.get("scope", "")),
            text=str(data.get("text", "")),
            rule_type=str(data.get("rule_type", "constraint")),
            max_words=int(data["max_words"]) if data.get("max_words") is not None else None,
            min_words=int(data["min_words"]) if data.get("min_words") is not None else None,
            authority=str(data.get("authority", "user")),
            verified_by_user=bool(data.get("verified_by_user", True)),
            source=str(data.get("source", "")),
            active=bool(data.get("active", True)),
            supersedes=data.get("supersedes"),
            superseded_by=data.get("superseded_by"),
        )


@dataclass
class WordCapEvaluation:
    scope: str
    word_count: int
    effective_cap: Optional[int]
    proposed_max_words: Optional[int] = None
    within_cap: bool = True
    silent_relaxation_detected: bool = False
    enforcing_rule_id: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "word_count": self.word_count,
            "effective_cap": self.effective_cap,
            "proposed_max_words": self.proposed_max_words,
            "within_cap": self.within_cap,
            "silent_relaxation_detected": self.silent_relaxation_detected,
            "enforcing_rule_id": self.enforcing_rule_id,
            "message": self.message,
        }


class InstructionRegistry:
    """Stores authoritative instruction rules and prevents silent word-cap relaxation or unverified constraints."""

    def __init__(self, rules: Optional[Iterable[InstructionRule]] = None) -> None:
        self.rules: list[InstructionRule] = []
        for r in rules or []:
            self.register(r)

    def register(self, rule: InstructionRule) -> None:
        if rule.supersedes:
            for prev in self.rules:
                if prev.rule_id == rule.supersedes:
                    prev.active = False
                    prev.superseded_by = rule.rule_id
        for idx, existing in enumerate(self.rules):
            if existing.rule_id == rule.rule_id:
                self.rules[idx] = rule
                return
        self.rules.append(rule)

    def active_rules(self, *, scope: Optional[str] = None) -> list[InstructionRule]:
        out = [r for r in self.rules if r.active and not r.superseded_by]
        if scope is not None:
            sc_low = scope.strip().lower()
            out = [r for r in out if r.scope.strip().lower() == sc_low]
        return out

    def unverified_rules(self) -> list[InstructionRule]:
        return [r for r in self.active_rules() if not r.verified_by_user]

    def evaluate_word_cap(
        self,
        scope: str,
        text_or_count: str | int,
        *,
        proposed_max_words: Optional[int] = None,
    ) -> WordCapEvaluation:
        if isinstance(text_or_count, int):
            wc = text_or_count
        else:
            wc = len(re.findall(r"\b\S+\b", normalize_scientific_text(text_or_count or "")))

        capped = [r for r in self.active_rules(scope=scope) if r.max_words is not None]
        if not capped:
            within = True if proposed_max_words is None else wc <= proposed_max_words
            return WordCapEvaluation(
                scope=scope,
                word_count=wc,
                effective_cap=proposed_max_words,
                proposed_max_words=proposed_max_words,
                within_cap=within,
                silent_relaxation_detected=False,
                message="No prior registry word cap in scope.",
            )

        strictest = min(capped, key=lambda r: int(r.max_words or 0))
        eff_cap = int(strictest.max_words or 0)
        relaxed = proposed_max_words is not None and proposed_max_words > eff_cap
        within = wc <= eff_cap and not relaxed
        msg = (
            f"Rejected proposed cap {proposed_max_words} > strict cap {eff_cap} from '{strictest.rule_id}'."
            if relaxed
            else (
                f"Word count {wc} exceeds strict cap {eff_cap} ({strictest.rule_id})."
                if wc > eff_cap
                else f"Word count {wc}/{eff_cap} passes ({strictest.rule_id})."
            )
        )
        return WordCapEvaluation(
            scope=scope,
            word_count=wc,
            effective_cap=eff_cap,
            proposed_max_words=proposed_max_words,
            within_cap=within,
            silent_relaxation_detected=relaxed,
            enforcing_rule_id=strictest.rule_id,
            message=msg,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"rules": [r.to_dict() for r in self.rules]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstructionRegistry":
        return cls([InstructionRule.from_dict(r) for r in (data.get("rules") or [])])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "InstructionRegistry":
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls.from_dict(raw)


@dataclass
class StateEntry:
    entry_id: str
    key: str
    value: Any
    status: str = "active"
    timestamp: str = ""
    source: str = ""
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "key": self.key,
            "value": self.value,
            "status": self.status,
            "timestamp": self.timestamp,
            "source": self.source,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StateEntry":
        return cls(
            entry_id=str(data.get("entry_id", "")),
            key=str(data.get("key", "")),
            value=data.get("value"),
            status=str(data.get("status", "active")),
            timestamp=str(data.get("timestamp", "")),
            source=str(data.get("source", "")),
            supersedes=data.get("supersedes"),
            superseded_by=data.get("superseded_by"),
            notes=str(data.get("notes", "")),
        )


class SupersessionLedger:
    """Tracks versioned state/memory/changelog decisions and detects un-superseded key conflicts."""

    def __init__(self, entries: Optional[Iterable[StateEntry]] = None) -> None:
        self.entries: list[StateEntry] = []
        for e in entries or []:
            self.add(e)

    def add(self, entry: StateEntry) -> None:
        if entry.supersedes:
            for prev in self.entries:
                if prev.entry_id == entry.supersedes:
                    prev.status = "superseded"
                    prev.superseded_by = entry.entry_id
        for idx, existing in enumerate(self.entries):
            if existing.entry_id == entry.entry_id:
                self.entries[idx] = entry
                return
        self.entries.append(entry)

    def register(self, entry: StateEntry) -> None:
        self.add(entry)

    def active_entries(self) -> list[StateEntry]:
        return [e for e in self.entries if e.status == "active" and not e.superseded_by]

    def detect_unsuperseded_conflicts(self) -> list[dict[str, Any]]:
        grouped: dict[str, list[StateEntry]] = {}
        for entry in self.active_entries():
            norm_key = entry.key.strip().lower()
            grouped.setdefault(norm_key, []).append(entry)
        conflicts: list[dict[str, Any]] = []
        for key_low, items in sorted(grouped.items()):
            if len(items) > 1:
                conflicts.append(
                    {
                        "key": items[0].key,
                        "entry_ids": [i.entry_id for i in items],
                        "values": [i.value for i in items],
                        "message": (
                            f"Key '{items[0].key}' has {len(items)} active un-superseded entries: "
                            f"{', '.join(i.entry_id for i in items)}."
                        ),
                    }
                )
        return conflicts

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "unsuperseded_conflicts": self.detect_unsuperseded_conflicts(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SupersessionLedger":
        return cls([StateEntry.from_dict(e) for e in (data.get("entries") or [])])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SupersessionLedger":
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls.from_dict(raw)


@dataclass
class PreDeletionReport:
    verdict: TriStateVerdict = "PASS"
    allowed: bool = True
    approved_items: list[str] = field(default_factory=list)
    blocked_items: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "allowed": self.allowed,
            "approved_items": list(self.approved_items),
            "blocked_items": list(self.blocked_items),
        }

    def to_markdown(self) -> str:
        lines = [
            "## Pre-Deletion Safety Guard",
            f"- **Allowed**: `{self.allowed}` (`{self.verdict}`)",
            f"- **Approved deletions**: `{len(self.approved_items)}`",
            f"- **Blocked deletions**: `{len(self.blocked_items)}`",
        ]
        for b in self.blocked_items:
            lines.append(f"- [**{b['code']}**] `{b['item_id']}`: {b['message']}")
        return "\n".join(lines)


def check_pre_deletion_guard(
    items_to_delete: Sequence[Mapping[str, Any] | str],
    *,
    verified_nonexistent_ids: Sequence[str] = (),
    archived_backup_dir: Optional[str | Path] = None,
    user_approved_ids: Sequence[str] = (),
    require_backup: bool = True,
) -> PreDeletionReport:
    """Block unapproved or unarchived deletions unless items are user-approved or verified fabricated/nonexistent."""
    if not items_to_delete:
        return PreDeletionReport(verdict="VACUOUS", allowed=True)

    nonexistent_set = {str(x).strip() for x in verified_nonexistent_ids if str(x).strip()}
    approved_set = {str(x).strip() for x in user_approved_ids if str(x).strip()}
    backup_dir_exists = bool(archived_backup_dir and Path(archived_backup_dir).is_dir())

    approved_items: list[str] = []
    blocked_items: list[dict[str, str]] = []

    for pos, raw in enumerate(items_to_delete, start=1):
        if isinstance(raw, str):
            item_id = raw.strip()
            backup_path = ""
            has_backup = False
        else:
            item_id = str(raw.get("item_id") or raw.get("id") or raw.get("path") or f"item_{pos}").strip()
            backup_path = str(raw.get("backup_path") or "").strip()
            has_backup = bool(raw.get("has_backup", False)) or (bool(backup_path) and Path(backup_path).exists())

        if backup_dir_exists and (Path(archived_backup_dir) / Path(item_id).name).exists():
            has_backup = True
        elif backup_dir_exists and isinstance(raw, Mapping) and raw.get("archived", False):
            has_backup = True

        if item_id in nonexistent_set:
            approved_items.append(item_id)
            continue

        if item_id not in approved_set:
            blocked_items.append(
                {
                    "code": "UNAPPROVED_DELETION",
                    "item_id": item_id,
                    "message": f"Deletion of '{item_id}' requires explicit user approval or verified_nonexistent proof.",
                }
            )
            continue

        if require_backup and not has_backup:
            blocked_items.append(
                {
                    "code": "MISSING_PRE_DELETION_BACKUP",
                    "item_id": item_id,
                    "message": f"Deletion of '{item_id}' requires a verified archive/backup before removal.",
                }
            )
            continue

        approved_items.append(item_id)

    verdict: TriStateVerdict = "FAIL" if blocked_items else "PASS"
    return PreDeletionReport(
        verdict=verdict,
        allowed=(verdict != "FAIL"),
        approved_items=approved_items,
        blocked_items=blocked_items,
    )


@dataclass
class DomainControlReport:
    expected_domain: str
    declared_study_design: str = ""
    matched_required_terms: list[str] = field(default_factory=list)
    missing_required_terms: list[str] = field(default_factory=list)
    forbidden_term_hits: list[str] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)
    verdict: TriStateVerdict = "PASS"

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_domain": self.expected_domain,
            "declared_study_design": self.declared_study_design,
            "matched_required_terms": list(self.matched_required_terms),
            "missing_required_terms": list(self.missing_required_terms),
            "forbidden_term_hits": list(self.forbidden_term_hits),
            "findings": list(self.findings),
            "verdict": self.verdict,
            "passed": self.passed,
        }


def run_domain_control_check(
    text: str,
    *,
    expected_domain: str,
    declared_study_design: str = "",
    required_terms: Sequence[str] = (),
    forbidden_off_domain_terms: Sequence[str] = (),
    min_required_hits: int = 1,
) -> DomainControlReport:
    """Verify domain anchors are present and off-domain control templates/markers do not leak into output."""
    norm_text = normalize_scientific_text(text or "")
    report = DomainControlReport(
        expected_domain=expected_domain,
        declared_study_design=declared_study_design,
    )
    if not norm_text.strip():
        report.verdict = "VACUOUS"
        return report

    low = norm_text.lower()
    if declared_study_design and declared_study_design.strip().lower() != expected_domain.strip().lower():
        report.findings.append(
            {
                "code": "STUDY_DESIGN_MISMATCH",
                "message": (
                    f"Declared study design '{declared_study_design}' mismatches expected domain '{expected_domain}'."
                ),
            }
        )

    req_clean = [t.strip() for t in required_terms if t and t.strip()]
    for term in req_clean:
        if term.lower() in low:
            report.matched_required_terms.append(term)
        else:
            report.missing_required_terms.append(term)
    if req_clean:
        needed = min(max(1, min_required_hits), len(req_clean))
        if len(report.matched_required_terms) < needed:
            report.findings.append(
                {
                    "code": "MISSING_DOMAIN_ANCHORS",
                    "message": (
                        f"Only {len(report.matched_required_terms)}/{len(req_clean)} required domain terms matched "
                        f"(minimum {needed} required)."
                    ),
                }
            )

    for bad in forbidden_off_domain_terms:
        b_clean = bad.strip()
        if not b_clean:
            continue
        if re.search(rf"(?<!\w){re.escape(b_clean)}(?!\w)", norm_text, re.IGNORECASE):
            report.forbidden_term_hits.append(b_clean)
            report.findings.append(
                {
                    "code": "OFF_DOMAIN_CONTROL_LEAK",
                    "message": f"Off-domain control term '{b_clean}' leaked into '{expected_domain}' manuscript.",
                }
            )

    report.verdict = "FAIL" if report.findings else "PASS"
    return report


@dataclass
class UrlValidationReport:
    urls_found: list[str] = field(default_factory=list)
    validated_urls_matched: list[str] = field(default_factory=list)
    unvalidated_urls: list[str] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)
    verdict: TriStateVerdict = "PASS"

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "urls_found": list(self.urls_found),
            "validated_urls_matched": list(self.validated_urls_matched),
            "unvalidated_urls": list(self.unvalidated_urls),
            "findings": list(self.findings),
            "verdict": self.verdict,
            "passed": self.passed,
        }


def check_urls_validated(
    text: str,
    *,
    validated_urls: Optional[Iterable[str]] = None,
    allowed_domains: Sequence[str] = (),
    allow_doi_org: bool = False,
) -> UrlValidationReport:
    """Fail if prose/output emits raw URLs not present in the tool-validated URL set."""
    norm_text = normalize_scientific_text(text or "")
    report = UrlValidationReport()
    if not norm_text.strip():
        report.verdict = "VACUOUS"
        return report

    raw_urls = [_normalize_url(m.group(0)) for m in _URL_RE.finditer(norm_text)]
    dedup_urls: list[str] = []
    seen: set[str] = set()
    for u in raw_urls:
        if u and u not in seen:
            seen.add(u)
            dedup_urls.append(u)
    report.urls_found = dedup_urls

    val_set = {_normalize_url(u) for u in (validated_urls or []) if u and u.strip()}
    allowed_dom_set = {d.strip().lower() for d in allowed_domains if d and d.strip()}
    if allow_doi_org:
        allowed_dom_set.update({"doi.org", "dx.doi.org"})

    for u in dedup_urls:
        host = _extract_host(u)
        if u in val_set:
            report.validated_urls_matched.append(u)
            continue
        if host in _PLACEHOLDER_HOSTS or "placeholder" in u.lower():
            report.unvalidated_urls.append(u)
            report.findings.append(
                {
                    "code": "PLACEHOLDER_URL",
                    "url": u,
                    "message": f"Placeholder/local URL '{u}' cannot be emitted in verified output.",
                }
            )
            continue
        if host in allowed_dom_set:
            report.validated_urls_matched.append(u)
            continue
        report.unvalidated_urls.append(u)
        report.findings.append(
            {
                "code": "UNVALIDATED_URL",
                "url": u,
                "message": f"URL '{u}' was emitted without prior tool validation.",
            }
        )

    report.verdict = "FAIL" if report.findings else "PASS"
    return report
