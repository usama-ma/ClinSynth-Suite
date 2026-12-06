"""Claim ledger, cross-document numeric drift detector, and analysis-set registry.

Implements deterministic provenance tracking and cross-artifact verification:
- Strict ``ClaimStatus`` lifecycle (``COMPUTED``, ``READ_FROM_SOURCE``,
  ``INFERRED``, ``PENDING``, ``NOT_ESTABLISHED``, ``NOT_REPORTED``).
- Cross-document numeric registry checks across Abstract, Body, Tables,
  Supplement, Response Letter, and README (plus SHA-256 source-file lock).
- Inline and structured additive-decomposition and enumerated-total assertions.
- Post-patch stale-value sweep.
- Analysis-set registry guard blocking attribution of pooled/simulated/analyzed
  results to excluded, unpooled, unsimulated, or quarantined items.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text

ClaimStatus = Literal[
    "COMPUTED",
    "READ_FROM_SOURCE",
    "INFERRED",
    "PENDING",
    "NOT_ESTABLISHED",
    "NOT_REPORTED",
]

VALID_CLAIM_STATUSES: frozenset[str] = frozenset(
    {
        "COMPUTED",
        "READ_FROM_SOURCE",
        "INFERRED",
        "PENDING",
        "NOT_ESTABLISHED",
        "NOT_REPORTED",
    }
)

SourceLevel = Literal[
    "full_text",
    "abstract",
    "metadata_only",
    "tool_only",
    "not_reached",
    "unknown",
]

VALID_SOURCE_LEVELS: frozenset[str] = frozenset(
    {
        "full_text",
        "abstract",
        "metadata_only",
        "tool_only",
        "not_reached",
        "unknown",
    }
)

_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_KEY_VAL_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_\-/]{1,32})\s*="
    r"|(?:^|[.;,(\n])\s*([A-Za-z][A-Za-z0-9_\-/]{1,28}(?:\s+[A-Za-z0-9_\-/]{1,20}){0,2})\s*:"
    r")\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\b"
)
_INLINE_DECOMP_RE = re.compile(
    r"([-+]?\d[\d,]*(?:\.\d+)?)\s+(?:[A-Za-z/%]+\s+){0,4}\(\s*([^()\n]*?\+[^()\n]*)\s*\)"
)
_INLINE_ENTIRE_EQ_RE = re.compile(
    r"\b(?:entire|whole)\s+([-+]?\d[\d,]*(?:\.\d+)?)\b[^.\n]{0,80}\(\s*([-+]?\d[\d,]*(?:\.\d+)?(?:\s*[+\-]\s*[-+]?\d[\d,]*(?:\.\d+)?)+)\s*(?:=\s*([-+]?\d[\d,]*(?:\.\d+)?))?\s*\)",
    re.IGNORECASE,
)
_ENUM_TOTAL_RE = re.compile(
    r"\b(?:all\s+)?(\d+)\s+(?:comments?|studies|trials|items|criteria|candidates|records|papers)\b[^.\n()]{0,40}\(([^()\n]+)\)",
    re.IGNORECASE,
)
_ENUM_OF_COLON_RE = re.compile(
    r"\b(\d+)\s+of\s+\d+\s+(?:comments?|studies|trials|items|criteria|candidates|records|papers)\b[^.:\n]{0,30}:\s*([^.\n]+)",
    re.IGNORECASE,
)
_RANGE_ITEM_RE = re.compile(r"\b[A-Za-z]+\d*\s+(\d+)\s*[-–]\s*(\d+)\b")
_NAMED_COUNT_RE = re.compile(r"(?:\(\s*(\d+)\s*\)|:\s*(\d+)\b)")

_EXCLUSION_DISCLAIMER_RE = re.compile(
    r"\b(?:"
    r"(?:was|were|is|are)\s+(?:excluded|quarantined|omitted|dropped|removed)"
    r"|excluded\s+(?:from|in\s+sensitivity)"
    r"|not\s+(?:pooled|included|simulated|analy[sz]ed|decomposed)"
    r"|never\s+(?:pooled|included|simulated|analy[sz]ed|decomposed)"
    r"|unpooled|unsimulated|non-pooled"
    r")\b",
    re.IGNORECASE,
)

_ATTRIBUTION_SIGNAL_RE = re.compile(
    r"(?:\b(?:"
    r"contribut(?:e|ed|es|ing)|show(?:s|ed)|demonstrat(?:e|ed)|exhibit(?:s|ed)"
    r"|pooled|analy[sz]ed|simulat(?:e|ed|ion)|decompos(?:e|ed|ition)"
    r"|binding\s+energy|effect\s+size|odds\s+ratio|aor\b|mean|median|occupancy|scored|achieved"
    r")\b|=)",
    re.IGNORECASE,
)


def _to_float(raw: Any) -> Optional[float]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = normalize_scientific_text(raw).replace(",", "").strip().rstrip("%")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


@dataclass
class ClaimRecord:
    """Authoritative claim ledger entry with provenance, locator, glossary, & hash lock."""

    claim_id: str
    key: str
    value: Any
    unit: str = ""
    source_path: str = ""
    source_sha256: str = ""
    extraction_method: str = ""
    execution_id: str = ""
    status: ClaimStatus = "NOT_ESTABLISHED"
    tolerance: float = 0.01
    aliases: list[str] = field(default_factory=list)
    superseded_values: list[Any] = field(default_factory=list)
    source_level: SourceLevel = "unknown"
    ref_id: Optional[int | str] = None
    locator: dict[str, str] = field(default_factory=dict)
    quote: str = ""
    retrieval_method: str = ""
    verified_by: Literal["agent", "human", "none"] = "none"
    direction: Literal["supports", "contradicts", "neutral", "unspecified"] = "unspecified"
    glossary: dict[str, str] = field(default_factory=dict)
    primary_endpoint: str = ""
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in VALID_CLAIM_STATUSES:
            raise ValueError(
                f"Invalid claim status {self.status!r}. Allowed: {sorted(VALID_CLAIM_STATUSES)}"
            )
        if self.source_level not in VALID_SOURCE_LEVELS:
            raise ValueError(
                f"Invalid source_level {self.source_level!r}. Allowed: {sorted(VALID_SOURCE_LEVELS)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClaimLedger:
    """Registry storing verified values, sources, SHA-256 digests, and superseded tokens."""

    def __init__(self, records: Optional[Iterable[ClaimRecord]] = None) -> None:
        self._records: dict[str, ClaimRecord] = {}
        for rec in records or []:
            self.register(rec)

    @property
    def records(self) -> list[ClaimRecord]:
        return list(self._records.values())

    def active_records(self) -> list[ClaimRecord]:
        return [r for r in self._records.values() if not r.superseded_by]

    @staticmethod
    def compute_file_sha256(path: Path | str) -> str:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Source file not found for hashing: {p}")
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def register(self, record: ClaimRecord | Mapping[str, Any]) -> ClaimRecord:
        if isinstance(record, Mapping):
            loc_raw = record.get("locator") or {}
            glo_raw = record.get("glossary") or {}
            rec = ClaimRecord(
                claim_id=str(record["claim_id"]),
                key=str(record["key"]),
                value=record.get("value"),
                unit=str(record.get("unit") or ""),
                source_path=str(record.get("source_path") or ""),
                source_sha256=str(record.get("source_sha256") or ""),
                extraction_method=str(record.get("extraction_method") or ""),
                execution_id=str(record.get("execution_id") or ""),
                status=record.get("status", "NOT_ESTABLISHED"),
                tolerance=float(record.get("tolerance", 0.01)),
                aliases=[str(a) for a in (record.get("aliases") or [])],
                superseded_values=list(record.get("superseded_values") or []),
                source_level=record.get("source_level", "unknown"),
                ref_id=record.get("ref_id"),
                locator={str(k): str(v) for k, v in loc_raw.items()} if isinstance(loc_raw, Mapping) else {},
                quote=str(record.get("quote") or ""),
                retrieval_method=str(record.get("retrieval_method") or ""),
                verified_by=record.get("verified_by", "none"),
                direction=record.get("direction", "unspecified"),
                glossary={str(k): str(v) for k, v in glo_raw.items()} if isinstance(glo_raw, Mapping) else {},
                primary_endpoint=str(record.get("primary_endpoint") or ""),
                supersedes=str(record["supersedes"]) if record.get("supersedes") else None,
                superseded_by=str(record["superseded_by"]) if record.get("superseded_by") else None,
            )
        else:
            rec = record
        if rec.supersedes and rec.supersedes in self._records:
            self._records[rec.supersedes].superseded_by = rec.claim_id
        for existing in self._records.values():
            if existing.supersedes == rec.claim_id and not rec.superseded_by:
                rec.superseded_by = existing.claim_id
                break
        self._records[rec.claim_id] = rec
        return rec

    def get(self, claim_id: str) -> Optional[ClaimRecord]:
        return self._records.get(claim_id)

    def find_by_key(self, key: str) -> list[ClaimRecord]:
        target = (key or "").strip().lower()
        return [
            r
            for r in self._records.values()
            if r.key.strip().lower() == target or target in {a.strip().lower() for a in r.aliases}
        ]

    def verify_source_hashes(self, base_dir: Optional[Path | str] = None) -> list[dict[str, str]]:
        """Return mismatches where a claim's ``source_path`` hash differs from ``source_sha256``."""
        mismatches: list[dict[str, str]] = []
        root = Path(base_dir) if base_dir else None
        for rec in self._records.values():
            if not rec.source_path or not rec.source_sha256:
                continue
            cand = Path(rec.source_path)
            if not cand.is_file() and root is not None:
                cand = root / rec.source_path
            if not cand.is_file():
                mismatches.append(
                    {
                        "claim_id": rec.claim_id,
                        "source_path": rec.source_path,
                        "reason": "Source file missing on disk.",
                    }
                )
                continue
            actual = self.compute_file_sha256(cand)
            if actual.lower() != rec.source_sha256.lower():
                mismatches.append(
                    {
                        "claim_id": rec.claim_id,
                        "source_path": str(cand),
                        "expected_sha256": rec.source_sha256,
                        "actual_sha256": actual,
                        "reason": "Source file SHA-256 changed after claim extraction.",
                    }
                )
        return mismatches

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"claims": [r.to_dict() for r in self._records.values()]}
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "ClaimLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        raw_items = data if isinstance(data, list) else data.get("claims") or []
        ledger = cls()
        for item in raw_items:
            if isinstance(item, Mapping):
                ledger.register(item)
        return ledger


@dataclass
class DriftFinding:
    code: str
    key: str
    document: str
    message: str
    severity: str = "error"
    expected: Any = None
    found: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossDocumentDriftReport:
    verdict: TriStateVerdict = "VACUOUS"
    checked_documents: list[str] = field(default_factory=list)
    checked_keys: int = 0
    checks_executed: int = 0
    findings: list[DriftFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "checked_documents": list(self.checked_documents),
            "checked_keys": self.checked_keys,
            "checks_executed": self.checks_executed,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Cross-Document Drift Audit: {self.verdict}",
            "",
            f"- Documents checked: {len(self.checked_documents)}",
            f"- Keys checked: {self.checked_keys}",
            f"- Checks executed: {self.checks_executed}",
            f"- Findings: {len(self.findings)}",
            "",
        ]
        for f in self.findings:
            lines.append(f"- **[{f.code}] ({f.document} / {f.key})**: {f.message}")
        return "\n".join(lines).strip() + "\n"


def _eval_signed_expr(expr: str) -> Optional[float]:
    tokens = re.findall(r"([+\-]?)\s*(\d[\d,]*(?:\.\d+)?)", expr)
    if len(tokens) < 2:
        return None
    total = 0.0
    for sign, num_str in tokens:
        val = float(num_str.replace(",", ""))
        if sign == "-":
            total -= val
        else:
            total += val
    return total


def _parse_enumerated_counts(tail_text: str) -> list[int]:
    counts: list[int] = []
    seen_spans: list[tuple[int, int]] = []
    for rm in _RANGE_ITEM_RE.finditer(tail_text):
        lo, hi = int(rm.group(1)), int(rm.group(2))
        if hi >= lo:
            counts.append(hi - lo + 1)
            seen_spans.append((rm.start(), rm.end()))
    for nm in _NAMED_COUNT_RE.finditer(tail_text):
        if any(s <= nm.start() and nm.end() <= e for s, e in seen_spans):
            continue
        raw_num = nm.group(1) or nm.group(2)
        if raw_num is not None:
            counts.append(int(raw_num))
    return counts


def audit_cross_document_drift(
    files: Mapping[str, str],
    ledger: Optional[ClaimLedger] = None,
    *,
    decompositions: Optional[Sequence[Mapping[str, Any]]] = None,
    enumerated_totals: Optional[Sequence[Mapping[str, Any]]] = None,
    old_values: Optional[Mapping[str, Sequence[Any]]] = None,
    tolerance: float = 0.01,
) -> CrossDocumentDriftReport:
    """Detect value drift across documents, broken decompositions, bad totals, and stale values."""
    non_empty_files = {k: normalize_scientific_text(v or "") for k, v in (files or {}).items() if (v or "").strip()}
    report = CrossDocumentDriftReport(checked_documents=sorted(non_empty_files.keys()))

    if not non_empty_files:
        report.verdict = "VACUOUS"
        return report

    # 1. Explicit ledger key verification across every document
    keys_seen: set[str] = set()
    reported_conflicts: set[str] = set()
    if ledger is not None:
        for rec in ledger.records:
            expected_num = _to_float(rec.value)
            rec_tol = float(rec.tolerance if rec.tolerance is not None else tolerance)
            terms = [rec.key] + list(rec.aliases)
            term_alt = "|".join(re.escape(t) for t in terms if t.strip())
            if not term_alt:
                continue
            pat = re.compile(
                rf"(?<![A-Za-z0-9_])(?:{term_alt})\b[^.\n]{{0,32}}?(?:=|:|\bof\b|\bis\b)?\s*([-+]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)",
                re.IGNORECASE,
            )
            ledger_obs: list[tuple[str, float, str]] = []
            for doc_name, text in non_empty_files.items():
                for match in pat.finditer(text):
                    found_raw = match.group(1)
                    found_num = _to_float(found_raw)
                    if found_num is None:
                        continue
                    report.checks_executed += 1
                    keys_seen.add(rec.key)
                    ledger_obs.append((doc_name, found_num, found_raw))
                    if expected_num is not None and abs(found_num - expected_num) > rec_tol:
                        report.findings.append(
                            DriftFinding(
                                code="LEDGER_VALUE_DRIFT",
                                key=rec.key,
                                document=doc_name,
                                message=(
                                    f"Document reports {found_raw}, contradicting locked ledger value "
                                    f"{rec.value} {rec.unit}".strip()
                                ),
                                expected=rec.value,
                                found=found_raw,
                            )
                        )
            docs_present = {o[0] for o in ledger_obs}
            if len(docs_present) >= 2:
                vals = [o[1] for o in ledger_obs]
                if max(vals) - min(vals) > rec_tol:
                    summary = ", ".join(f"{d}={raw}" for d, _v, raw in ledger_obs)
                    report.findings.append(
                        DriftFinding(
                            code="CROSS_DOCUMENT_CONFLICT",
                            key=rec.key,
                            document="; ".join(sorted(docs_present)),
                            message=f"Conflicting values across documents for '{rec.key}': {summary}.",
                            expected=ledger_obs[0][2],
                            found=summary,
                        )
                    )
                    for t in terms:
                        if t.strip():
                            reported_conflicts.add(re.sub(r"\s+", " ", t.strip().lower()))

    # 2. Implicit cross-document key=value consistency across >=2 documents
    kv_obs: dict[str, list[tuple[str, float, str]]] = {}
    for doc_name, text in non_empty_files.items():
        for match in _KEY_VAL_RE.finditer(text):
            raw_key = re.sub(r"\s+", " ", (match.group(1) or match.group(2) or "").strip().lower())
            num_str = match.group(3)
            if raw_key in {"n", "p", "table", "figure", "fig", "doi"} or len(raw_key) < 3:
                continue
            if raw_key in reported_conflicts:
                continue
            num_val = _to_float(num_str)
            if num_val is not None:
                kv_obs.setdefault(raw_key, []).append((doc_name, num_val, num_str))

    for raw_key, obs in kv_obs.items():
        docs_present = {o[0] for o in obs}
        if len(docs_present) < 2:
            continue
        keys_seen.add(raw_key)
        report.checks_executed += 1
        vals = [o[1] for o in obs]
        if max(vals) - min(vals) > tolerance:
            summary = ", ".join(f"{d}={raw}" for d, _v, raw in obs)
            report.findings.append(
                DriftFinding(
                    code="CROSS_DOCUMENT_CONFLICT",
                    key=raw_key,
                    document="; ".join(sorted(docs_present)),
                    message=f"Conflicting values across documents for '{raw_key}': {summary}.",
                    expected=obs[0][2],
                    found=summary,
                )
            )

    # 3. Explicit and inline additive decompositions
    for idx, dec in enumerate(decompositions or []):
        report.checks_executed += 1
        name = str(dec.get("name") or f"decomposition_{idx+1}")
        keys_seen.add(name)
        total = _to_float(dec.get("total"))
        parts = [_to_float(p) for p in (dec.get("parts") or [])]
        tol = float(dec.get("tol", tolerance))
        if total is None or any(p is None for p in parts):
            report.findings.append(
                DriftFinding(
                    code="DECOMPOSITION_MISMATCH",
                    key=name,
                    document=str(dec.get("document") or "ledger"),
                    message=f"Non-numeric total/parts in decomposition '{name}'.",
                )
            )
            continue
        part_sum = sum(p for p in parts if p is not None)
        if abs(part_sum - total) > tol:
            report.findings.append(
                DriftFinding(
                    code="DECOMPOSITION_MISMATCH",
                    key=name,
                    document=str(dec.get("document") or "ledger"),
                    message=f"Additive decomposition fails: sum(parts)={part_sum:g} != total={total:g} (tol={tol}).",
                    expected=total,
                    found=part_sum,
                )
            )

    for doc_name, text in non_empty_files.items():
        for match in _INLINE_DECOMP_RE.finditer(text):
            paren = match.group(2)
            rhs_match = re.search(r"=\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$", paren)
            lhs_paren = paren[: rhs_match.start()] if rhs_match else paren
            # Only evaluate when components are labeled words + numbers, e.g. "(4,981 solute + 34,692 waters)"
            if not re.search(r"\d[\d,]*(?:\.\d+)?\s+[A-Za-z]+", lhs_paren):
                continue
            part_nums = [float(n.replace(",", "")) for n in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", lhs_paren)]
            if len(part_nums) < 2:
                continue
            total_val = float(match.group(1).replace(",", ""))
            report.checks_executed += 1
            keys_seen.add("inline_decomposition")
            part_sum = sum(part_nums)
            rhs_val = float(rhs_match.group(1).replace(",", "")) if rhs_match else None
            if abs(part_sum - total_val) > tolerance or (
                rhs_val is not None and abs(rhs_val - total_val) > tolerance
            ):
                report.findings.append(
                    DriftFinding(
                        code="DECOMPOSITION_MISMATCH",
                        key="inline_decomposition",
                        document=doc_name,
                        message=(
                            f"Inline decomposition mismatch: stated {total_val:g}, "
                            f"but components in '({paren})' sum to {part_sum:g}."
                        ),
                        expected=total_val,
                        found=part_sum,
                    )
                )

        for match in _INLINE_ENTIRE_EQ_RE.finditer(text):
            stated_net = float(match.group(1).replace(",", ""))
            computed_net = _eval_signed_expr(match.group(2))
            rhs = float(match.group(3).replace(",", "")) if match.group(3) else None
            if computed_net is None:
                continue
            report.checks_executed += 1
            keys_seen.add("inline_entire_claim")
            if abs(computed_net - stated_net) > tolerance or (rhs is not None and abs(rhs - stated_net) > tolerance):
                report.findings.append(
                    DriftFinding(
                        code="DECOMPOSITION_MISMATCH",
                        key="inline_entire_claim",
                        document=doc_name,
                        message=(
                            f"Prose claims entire net {stated_net:g}, contradicting "
                            f"component expression '{match.group(2)}' (= {computed_net:g})."
                        ),
                        expected=stated_net,
                        found=rhs if rhs is not None else computed_net,
                    )
                )

    # 4. Enumerated total checks (explicit & inline)
    for idx, et in enumerate(enumerated_totals or []):
        report.checks_executed += 1
        label = str(et.get("label") or f"enumerated_{idx+1}")
        keys_seen.add(label)
        stated = int(et["stated_total"])
        parts = [int(p) for p in (et.get("parts") or [])]
        if sum(parts) != stated:
            report.findings.append(
                DriftFinding(
                    code="ENUMERATED_TOTAL_MISMATCH",
                    key=label,
                    document=str(et.get("document") or "ledger"),
                    message=f"Stated total {stated} != sum of enumerated parts {sum(parts)} ({parts}).",
                    expected=stated,
                    found=sum(parts),
                )
            )

    for doc_name, text in non_empty_files.items():
        for pattern in (_ENUM_TOTAL_RE, _ENUM_OF_COLON_RE):
            for match in pattern.finditer(text):
                stated = int(match.group(1))
                counts = _parse_enumerated_counts(match.group(2))
                if len(counts) < 2:
                    continue
                report.checks_executed += 1
                keys_seen.add("enumerated_total")
                if sum(counts) != stated:
                    report.findings.append(
                        DriftFinding(
                            code="ENUMERATED_TOTAL_MISMATCH",
                            key="enumerated_total",
                            document=doc_name,
                            message=(
                                f"Enumerated total mismatch: stated {stated}, "
                                f"but listed parts {counts} sum to {sum(counts)}."
                            ),
                            expected=stated,
                            found=sum(counts),
                        )
                    )

    # 5. Stale old-value sweep
    stale_targets: list[tuple[str, list[str], Any]] = []
    if ledger is not None:
        for rec in ledger.records:
            for old_v in rec.superseded_values:
                stale_targets.append((rec.key, [rec.key] + list(rec.aliases), old_v))
    if isinstance(old_values, Mapping):
        for k, vals in old_values.items():
            for old_v in vals or []:
                stale_targets.append((str(k), [str(k)], old_v))
    elif old_values:
        for old_v in old_values:
            stale_targets.append(("stale_value", [], old_v))

    for key, terms, stale_val in stale_targets:
        stale_str = normalize_scientific_text(str(stale_val)).strip()
        if not stale_str:
            continue
        keys_seen.add(key)
        val_pat = re.compile(rf"(?<![\d.]){re.escape(stale_str)}(?!\d)(?!\.\d)")
        term_pat = (
            re.compile("|".join(rf"\b{re.escape(t)}\b" for t in terms if t.strip()), re.IGNORECASE)
            if terms and any(t.strip() for t in terms)
            else None
        )
        for doc_name, text in non_empty_files.items():
            report.checks_executed += 1
            for vm in val_pat.finditer(text):
                if term_pat is None:
                    matched = True
                else:
                    win = text[max(0, vm.start() - 80) : min(len(text), vm.end() + 80)]
                    matched = bool(term_pat.search(win)) or bool(
                        isinstance(old_values, Mapping) and key in old_values
                    )
                if matched:
                    report.findings.append(
                        DriftFinding(
                            code="STALE_VALUE_SURVIVED",
                            key=key,
                            document=doc_name,
                            message=f"Superseded/old value '{stale_str}' for '{key}' still present in {doc_name}.",
                            expected="updated ledger value",
                            found=stale_str,
                        )
                    )
                    break

    report.checked_keys = len(keys_seen)
    if report.findings:
        report.verdict = "FAIL"
    elif report.checks_executed == 0:
        report.verdict = "VACUOUS"
    else:
        report.verdict = "PASS"
    return report


@dataclass
class AnalysisSetRegistry:
    """Tracks included, pooled, simulated, and excluded/quarantined items."""

    included_studies: list[str] = field(default_factory=list)
    pooled_studies: list[str] = field(default_factory=list)
    quarantined_studies: list[str] = field(default_factory=list)
    excluded_studies: list[str] = field(default_factory=list)
    unpooled_studies: list[str] = field(default_factory=list)
    unsimulated_items: list[str] = field(default_factory=list)

    @property
    def unanalyzed_items(self) -> list[str]:
        items: list[str] = []
        seen: set[str] = set()
        candidates = (
            list(self.quarantined_studies)
            + list(self.excluded_studies)
            + list(self.unpooled_studies)
            + list(self.unsimulated_items)
        )
        if self.pooled_studies:
            pooled_low = {s.lower() for s in self.pooled_studies}
            for inc in self.included_studies:
                if inc.lower() not in pooled_low:
                    candidates.append(inc)
        for item in candidates:
            cleaned = (item or "").strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                items.append(cleaned)
        return items

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "AnalysisSetRegistry":
        return cls(
            included_studies=[str(x).strip() for x in (data.get("included_studies") or []) if str(x).strip()],
            pooled_studies=[str(x).strip() for x in (data.get("pooled_studies") or []) if str(x).strip()],
            quarantined_studies=[str(x).strip() for x in (data.get("quarantined_studies") or []) if str(x).strip()],
            excluded_studies=[
                str(x).strip()
                for x in (data.get("excluded_studies") or data.get("excluded_items") or [])
                if str(x).strip()
            ],
            unpooled_studies=[str(x).strip() for x in (data.get("unpooled_studies") or []) if str(x).strip()],
            unsimulated_items=[str(x).strip() for x in (data.get("unsimulated_items") or []) if str(x).strip()],
        )


@dataclass
class AnalysisSetReport:
    verdict: TriStateVerdict = "VACUOUS"
    unanalyzed_items_checked: list[str] = field(default_factory=list)
    findings: list[DriftFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "unanalyzed_items_checked": list(self.unanalyzed_items_checked),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def load_analysis_sets(project_dir: Path | str) -> AnalysisSetRegistry:
    """Load analysis-set membership from ``meta/analysis_sets.json`` or ``study_spec.json``."""
    proj = Path(project_dir)
    merged: dict[str, Any] = {}
    spec_path = proj / "study_spec.json"
    if spec_path.is_file():
        spec_raw = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        if isinstance(spec_raw.get("analysis_sets"), Mapping):
            merged.update(spec_raw["analysis_sets"])
    meta_path = proj / "meta" / "analysis_sets.json"
    if meta_path.is_file():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if isinstance(meta_raw, Mapping):
            merged.update(meta_raw)
    return AnalysisSetRegistry.from_mapping(merged)


def audit_analysis_sets(
    prose_or_sections: str | Mapping[str, str],
    analysis_sets: AnalysisSetRegistry | Mapping[str, Any],
) -> AnalysisSetReport:
    """Flag prose that attributes pooled/simulated/analyzed data to excluded/unpooled items."""
    registry = (
        analysis_sets
        if isinstance(analysis_sets, AnalysisSetRegistry)
        else AnalysisSetRegistry.from_mapping(analysis_sets)
    )
    unanalyzed = registry.unanalyzed_items
    docs = (
        {"draft": prose_or_sections}
        if isinstance(prose_or_sections, str)
        else dict(prose_or_sections or {})
    )
    non_empty = {k: v for k, v in docs.items() if (v or "").strip()}
    report = AnalysisSetReport(unanalyzed_items_checked=unanalyzed)

    if not unanalyzed or not non_empty:
        report.verdict = "VACUOUS"
        return report

    for doc_name, text in non_empty.items():
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", stripped):
                if _EXCLUSION_DISCLAIMER_RE.search(sentence):
                    continue
                for item in unanalyzed:
                    item_pat = re.compile(rf"(?<![\w]){re.escape(item)}(?![\w])", re.IGNORECASE)
                    if item_pat.search(sentence) and _ATTRIBUTION_SIGNAL_RE.search(sentence):
                        report.findings.append(
                            DriftFinding(
                                code="UNANALYZED_ITEM_ATTRIBUTED",
                                key=item,
                                document=doc_name,
                                message=(
                                    f"Excluded/unpooled/unsimulated item '{item}' is attributed "
                                    f"analyzed results in '{doc_name}': {sentence}"
                                ),
                                expected="excluded / not simulated / not pooled",
                                found=sentence,
                            )
                        )

    report.verdict = "FAIL" if report.findings else "PASS"
    return report


# ---------------------------------------------------------------------------
# Phase 5D: Provenance Gate, Retired-Phrase Registry, Derived Numbers & Ledgers
# ---------------------------------------------------------------------------


def validate_claim_provenance(
    ledger: ClaimLedger,
    *,
    retrieved_texts: Optional[Mapping[str, str]] = None,
    block_non_primary: bool = True,
) -> dict[str, Any]:
    """Verify source_level provenance, section locators, quote matching, and glossary consistency."""
    active = ledger.active_records()
    counts: dict[str, int] = {lvl: 0 for lvl in sorted(VALID_SOURCE_LEVELS)}
    findings: list[DriftFinding] = []

    if not active:
        return {
            "verdict": "VACUOUS",
            "passed": True,
            "checked_count": 0,
            "counts_by_source_level": counts,
            "finding_count": 0,
            "findings": [],
        }

    blocked_levels = {"tool_only", "not_reached", "metadata_only"}
    glossary_by_ref: dict[str, dict[str, tuple[str, str]]] = {}
    checked = 0

    for rec in active:
        checked += 1
        lvl = rec.source_level if rec.source_level in VALID_SOURCE_LEVELS else "unknown"
        counts[lvl] = counts.get(lvl, 0) + 1

        if block_non_primary and lvl in blocked_levels:
            findings.append(
                DriftFinding(
                    code="PROVENANCE_BLOCKED",
                    key=rec.key,
                    document=rec.source_path or rec.claim_id,
                    message=(
                        f"Claim '{rec.claim_id}' ({rec.key}) relies on non-primary source_level='{lvl}', "
                        "which is blocked from manuscript entry."
                    ),
                    expected="full_text or abstract",
                    found=lvl,
                )
            )

        if rec.quote.strip():
            sec = str((rec.locator or {}).get("section") or "").strip()
            if not sec:
                findings.append(
                    DriftFinding(
                        code="MISSING_LOCATOR_SECTION",
                        key=rec.key,
                        document=rec.source_path or rec.claim_id,
                        message=f"Quoted claim '{rec.claim_id}' lacks a section tag in locator.",
                        expected="locator.section",
                        found=dict(rec.locator or {}),
                    )
                )
            if retrieved_texts is not None:
                cand_keys = [
                    rec.claim_id,
                    str(rec.ref_id) if rec.ref_id is not None else "",
                    rec.source_path,
                    Path(rec.source_path).name if rec.source_path else "",
                ]
                matched_text: Optional[str] = None
                for ck in cand_keys:
                    if ck and ck in retrieved_texts:
                        matched_text = retrieved_texts[ck]
                        break
                if matched_text is not None:
                    q_norm = re.sub(r"\s+", " ", normalize_scientific_text(rec.quote)).strip().lower()
                    t_norm = re.sub(r"\s+", " ", normalize_scientific_text(matched_text)).strip().lower()
                    if q_norm and q_norm not in t_norm:
                        findings.append(
                            DriftFinding(
                                code="QUOTE_NOT_IN_RETRIEVED_TEXT",
                                key=rec.key,
                                document=rec.source_path or rec.claim_id,
                                message=(
                                    f"Quoted text for claim '{rec.claim_id}' does not match retrieved source text."
                                ),
                                expected=rec.quote,
                                found="mismatch",
                            )
                        )

        ref_scope = str(rec.ref_id if rec.ref_id is not None else (rec.source_path or rec.claim_id))
        ref_glossary = glossary_by_ref.setdefault(ref_scope, {})
        for term, defn in (rec.glossary or {}).items():
            t_key = term.strip().lower()
            d_val = defn.strip()
            if not t_key or not d_val:
                continue
            prev = ref_glossary.get(t_key)
            if prev is None:
                ref_glossary[t_key] = (d_val, rec.claim_id)
            elif prev[0].lower() != d_val.lower():
                findings.append(
                    DriftFinding(
                        code="GLOSSARY_TERM_CONFLICT",
                        key=f"{ref_scope}:{term}",
                        document=rec.source_path or rec.claim_id,
                        message=(
                            f"Conflicting definitions for assay term '{term}' in ref '{ref_scope}': "
                            f"'{prev[0]}' ({prev[1]}) vs '{d_val}' ({rec.claim_id})."
                        ),
                        expected=prev[0],
                        found=d_val,
                    )
                )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": checked,
        "counts_by_source_level": counts,
        "finding_count": len(findings),
        "findings": [f.to_dict() for f in findings],
    }


def generate_ledger_declarations(ledger: ClaimLedger) -> dict[str, Any]:
    """Generate truthful source-appraisal declaration text strictly from active ledger counts."""
    active = ledger.active_records()
    counts: dict[str, int] = {lvl: 0 for lvl in sorted(VALID_SOURCE_LEVELS)}
    for rec in active:
        lvl = rec.source_level if rec.source_level in VALID_SOURCE_LEVELS else "unknown"
        counts[lvl] = counts.get(lvl, 0) + 1

    total = len(active)
    full_cnt = counts.get("full_text", 0)
    abs_cnt = counts.get("abstract", 0)
    meta_cnt = counts.get("metadata_only", 0)
    tool_cnt = counts.get("tool_only", 0)
    unreached_cnt = counts.get("not_reached", 0)
    unk_cnt = counts.get("unknown", 0)

    if total == 0:
        stmt = "No evidence-ledger claims are currently recorded."
    elif full_cnt == total:
        stmt = f"All {total} cited claims in the evidence ledger were verified against retrieved full-text primary sources."
    else:
        stmt = (
            f"Of {total} cited claims in the evidence ledger, {full_cnt} were verified against full-text primary sources, "
            f"{abs_cnt} at abstract level, {meta_cnt} from bibliographic metadata only, {tool_cnt} from secondary tool summaries, "
            f"{unreached_cnt} not reached, and {unk_cnt} unclassified."
        )

    return {
        "total_active_claims": total,
        "counts_by_source_level": counts,
        "all_full_text": total > 0 and full_cnt == total,
        "statement": stmt,
    }


@dataclass
class RetiredClaim:
    claim_id: str
    pattern: str
    is_regex: bool = False
    reason: str = ""
    replacement_note: str = ""
    status: Literal["retired", "withdrawn", "superseded"] = "retired"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_manuscript_into_sections(markdown_text: str) -> dict[str, str]:
    """Split a Markdown manuscript into heading sections plus labeled Table blocks."""
    sections: dict[str, list[str]] = {}
    current_sec = "FrontMatter"
    lines = (markdown_text or "").splitlines()
    heading_rx = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
    table_cap_rx = re.compile(r"^\s*(?:\*{1,2})?(Table\s+S?\d+)\b", re.IGNORECASE)

    table_counter = 0
    current_table_name: Optional[str] = None
    in_table_block = False

    i = 0
    while i < len(lines):
        raw = lines[i]
        hm = heading_rx.match(raw)
        if hm:
            current_sec = hm.group(2).strip()
            in_table_block = False
            current_table_name = None
            sections.setdefault(current_sec, [])
            i += 1
            continue

        tcm = table_cap_rx.match(raw)
        if tcm:
            current_table_name = re.sub(r"\s+", " ", tcm.group(1)).strip()
            sections.setdefault(current_sec, []).append(raw)
            sections.setdefault(current_table_name, []).append(raw)
            i += 1
            continue

        if raw.lstrip().startswith("|"):
            if not in_table_block:
                in_table_block = True
                if not current_table_name:
                    table_counter += 1
                    current_table_name = f"Table_{table_counter}"
            sections.setdefault(current_table_name, []).append(raw)
            sections.setdefault(current_sec, []).append(raw)
            i += 1
            continue

        if in_table_block and not raw.strip():
            in_table_block = False
            current_table_name = None

        if current_table_name and raw.strip().lower().startswith(("note:", "*note", "footnotes:", "**note")):
            sections.setdefault(current_table_name, []).append(raw)

        sections.setdefault(current_sec, []).append(raw)
        i += 1

    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def audit_retired_phrases(
    text_or_sections: str | Mapping[str, str],
    retired_claims: Sequence[RetiredClaim | Mapping[str, Any]],
) -> CrossDocumentDriftReport:
    """Scan all sections/tables/notes/abstract/declarations for survived retired or withdrawn claims."""
    if isinstance(text_or_sections, str):
        raw_secs = split_manuscript_into_sections(text_or_sections) or {"Manuscript": text_or_sections}
    else:
        raw_secs = dict(text_or_sections or {})
    non_empty = {k: normalize_scientific_text(v or "") for k, v in raw_secs.items() if (v or "").strip()}
    report = CrossDocumentDriftReport(checked_documents=sorted(non_empty.keys()))

    specs: list[RetiredClaim] = []
    for item in retired_claims or []:
        if isinstance(item, RetiredClaim):
            specs.append(item)
        elif isinstance(item, Mapping) and item.get("pattern"):
            specs.append(
                RetiredClaim(
                    claim_id=str(item.get("claim_id") or f"RET_{len(specs)+1}"),
                    pattern=str(item["pattern"]),
                    is_regex=bool(item.get("is_regex", False)),
                    reason=str(item.get("reason") or ""),
                    replacement_note=str(item.get("replacement_note") or ""),
                    status=item.get("status", "retired"),
                )
            )

    if not non_empty or not specs:
        report.verdict = "VACUOUS"
        return report

    for spec in specs:
        if spec.status not in {"retired", "withdrawn", "superseded"}:
            continue
        pat_str = spec.pattern if spec.is_regex else re.escape(normalize_scientific_text(spec.pattern))
        rx = re.compile(pat_str, re.IGNORECASE)
        for sec_name, sec_text in non_empty.items():
            report.checks_executed += 1
            m = rx.search(sec_text)
            if m:
                note = f" ({spec.reason})" if spec.reason else ""
                report.findings.append(
                    DriftFinding(
                        code="RETIRED_CLAIM_SURVIVED",
                        key=spec.claim_id,
                        document=sec_name,
                        message=(
                            f"Retired/withdrawn phrase '{m.group(0)}' (id={spec.claim_id}) survived in section '{sec_name}'{note}."
                        ),
                        expected=spec.replacement_note or "removed/updated claim",
                        found=m.group(0),
                    )
                )

    report.checked_keys = len(specs)
    report.verdict = "FAIL" if report.findings else "PASS"
    return report


def audit_figure_labels_against_text(
    figure_labels: Sequence[str],
    manuscript_text: str,
) -> list[DriftFinding]:
    """Verify every significant figure label/gene/biomarker is mentioned in manuscript prose or tables."""
    norm_text = normalize_scientific_text(manuscript_text or "")
    findings: list[DriftFinding] = []
    for raw_lbl in figure_labels or []:
        lbl = normalize_scientific_text(str(raw_lbl or "")).strip()
        if len(lbl) < 2:
            continue
        rx = re.compile(rf"(?<![A-Za-z0-9]){re.escape(lbl)}(?![A-Za-z0-9*])", re.IGNORECASE)
        if not rx.search(norm_text):
            findings.append(
                DriftFinding(
                    code="UNMENTIONED_FIGURE_LABEL",
                    key=lbl,
                    document="Figure_Labels",
                    message=f"Figure label '{lbl}' does not appear anywhere in manuscript text or tables.",
                    expected="referenced in manuscript body or tables",
                    found=lbl,
                )
            )
    return findings


def audit_markdown_table_tallies(markdown_text: str) -> list[DriftFinding]:
    """Check Markdown tables whose row counts contradict an immediately preceding headline total."""
    lines = (markdown_text or "").splitlines()
    findings: list[DriftFinding] = []
    headline_rx = re.compile(
        r"(?:total\s*(?::|=|of)?\s*(\d+)|\b(\d+)\s+(?:flagged|open|unique|included|excluded|total|studies|references?|papers?|items?|comments?|errors?|exceptions?)\b)",
        re.IGNORECASE,
    )
    count_hdr_rx = re.compile(
        r"^(?:count|n|#|refs?|references?|studies|items?|flagged|errors?|exceptions?|total|records?)$",
        re.IGNORECASE,
    )
    skip_first_rx = re.compile(r"^\*{0,2}(?:total|sum|overall|all)\*{0,2}\b", re.IGNORECASE)

    i = 0
    tbl_idx = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        start_i = i
        block: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i].strip())
            i += 1
        if len(block) < 3 or not re.match(r"^\|[\s:\-|]+\|$", block[1]):
            continue

        tbl_idx += 1
        # Search up to 5 non-empty lines before the table for a headline total
        headline_total: Optional[int] = None
        headline_line = ""
        look_cnt = 0
        j = start_i - 1
        while j >= 0 and look_cnt < 5:
            prev = lines[j].strip()
            j -= 1
            if not prev:
                continue
            look_cnt += 1
            hm = headline_rx.search(prev)
            if hm:
                headline_total = int(hm.group(1) or hm.group(2))
                headline_line = prev
                break
        if headline_total is None:
            continue

        headers = [c.strip() for c in block[0].strip("|").split("|")]
        col_idx: Optional[int] = None
        for ci, htxt in enumerate(headers):
            if count_hdr_rx.match(htxt):
                col_idx = ci
                break

        row_counts: list[int] = []
        for row_str in block[2:]:
            cells = [c.strip().strip("*") for c in row_str.strip("|").split("|")]
            if not cells or skip_first_rx.match(cells[0]):
                continue
            val_num: Optional[int] = None
            if col_idx is not None and col_idx < len(cells):
                if re.fullmatch(r"\d+", cells[col_idx]):
                    val_num = int(cells[col_idx])
            else:
                for cell in cells[1:]:
                    if re.fullmatch(r"\d+", cell):
                        val_num = int(cell)
                        break
            if val_num is not None:
                row_counts.append(val_num)

        if len(row_counts) >= 2 and sum(row_counts) != headline_total:
            findings.append(
                DriftFinding(
                    code="TABLE_TALLY_MISMATCH",
                    key=f"table_{tbl_idx}_tally",
                    document=f"Table_at_line_{start_i + 1}",
                    message=(
                        f"Headline states {headline_total} ('{headline_line}'), "
                        f"but table rows {row_counts} sum to {sum(row_counts)}."
                    ),
                    expected=headline_total,
                    found=sum(row_counts),
                )
            )
    return findings


def audit_single_manuscript_cross_section_drift(
    markdown_text: str,
    ledger: Optional[ClaimLedger] = None,
    *,
    retired_claims: Sequence[RetiredClaim | Mapping[str, Any]] = (),
    figure_labels: Sequence[str] = (),
    tolerance: float = 0.01,
) -> CrossDocumentDriftReport:
    """Split one Markdown manuscript into Abstract/Body/Tables and run full cross-section drift checks."""
    sections = split_manuscript_into_sections(markdown_text)
    report = audit_cross_document_drift(sections, ledger=ledger, tolerance=tolerance)
    all_findings = list(report.findings)
    checks_exec = report.checks_executed

    if retired_claims:
        ret_rep = audit_retired_phrases(sections, retired_claims)
        all_findings.extend(ret_rep.findings)
        checks_exec += ret_rep.checks_executed

    if figure_labels:
        checks_exec += len(figure_labels)
        all_findings.extend(audit_figure_labels_against_text(figure_labels, markdown_text))

    tally_findings = audit_markdown_table_tallies(markdown_text)
    if tally_findings:
        checks_exec += len(tally_findings)
        all_findings.extend(tally_findings)

    # Check internal primary-vs-abstract declaration contradiction (H11)
    norm_full = normalize_scientific_text(markdown_text or "")
    primary_claim = re.search(
        r"\b(?:every|all)\s+(?:cited\s+)?sources?\b[^.\n]{0,80}\b(?:primary\s+(?:published\s+)?form|read\s+in\s+full)\b",
        norm_full,
        re.IGNORECASE,
    )
    abstract_admit = re.search(
        r"\b(?:some|several|multiple|portion\s+of)\b[^.\n]{0,60}\babstract[\s\-]+level\b"
        r"|\babstract[\s\-]+level\s+(?:appraisal|review|extraction)\b",
        norm_full,
        re.IGNORECASE,
    )
    if primary_claim and abstract_admit:
        checks_exec += 1
        all_findings.append(
            DriftFinding(
                code="DECLARATION_CONTRADICTION",
                key="source_appraisal_depth",
                document="Declarations_vs_Limitations",
                message=(
                    f"Primary-form attestation ('{primary_claim.group(0)}') contradicts abstract-level limitation "
                    f"('{abstract_admit.group(0)}')."
                ),
                expected="consistent source appraisal statement generated from ledger",
                found=abstract_admit.group(0),
            )
        )

    final_verdict: TriStateVerdict
    if all_findings:
        final_verdict = "FAIL"
    elif checks_exec == 0:
        final_verdict = "VACUOUS"
    else:
        final_verdict = "PASS"

    return CrossDocumentDriftReport(
        verdict=final_verdict,
        checked_documents=sorted(sections.keys()),
        checked_keys=max(report.checked_keys, len(sections)),
        checks_executed=checks_exec,
        findings=all_findings,
    )


@dataclass
class DerivedNumberSpec:
    key: str
    formula: str
    inputs: dict[str, float]
    reported_value: float
    unit: str = ""
    tolerance: float = 0.05
    relative_tolerance: float = 0.0
    cross_source_range: Optional[tuple[float, float]] = None
    test_label: str = ""
    requires_test_label: bool = False


_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}


def _safe_eval_formula(formula: str, inputs: Mapping[str, float]) -> float:
    tree = ast.parse((formula or "").strip(), mode="eval")
    env = {str(k): float(v) for k, v in (inputs or {}).items()}

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unknown variable {node.id!r} in formula {formula!r}.")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments not allowed in formula math calls.")
            args = [_eval(a) for a in node.args]
            if node.func.id == "round" and len(args) == 2:
                if args[1] != int(args[1]):
                    raise ValueError(f"round() second argument must be an integer, got {args[1]!r}.")
                return float(round(args[0], int(args[1])))
            return float(_SAFE_MATH_FUNCS[node.func.id](*args))
        raise ValueError(f"Disallowed AST node in derived formula: {type(node).__name__}")

    return float(_eval(tree))


def verify_derived_numbers(
    specs: Sequence[DerivedNumberSpec | Mapping[str, Any]],
) -> dict[str, Any]:
    """Recompute derived quantitative figures from inputs & formula, flagging drift & missing test labels."""
    parsed: list[DerivedNumberSpec] = []
    for item in specs or []:
        if isinstance(item, DerivedNumberSpec):
            parsed.append(item)
        elif isinstance(item, Mapping):
            parsed.append(
                DerivedNumberSpec(
                    key=str(item["key"]),
                    formula=str(item["formula"]),
                    inputs={str(k): float(v) for k, v in (item.get("inputs") or {}).items()},
                    reported_value=float(item["reported_value"]),
                    unit=str(item.get("unit") or ""),
                    tolerance=float(item.get("tolerance", 0.05)),
                    relative_tolerance=float(item.get("relative_tolerance", 0.0)),
                    cross_source_range=(
                        (float(item["cross_source_range"][0]), float(item["cross_source_range"][1]))
                        if item.get("cross_source_range")
                        else None
                    ),
                    test_label=str(item.get("test_label") or ""),
                    requires_test_label=bool(item.get("requires_test_label", False)),
                )
            )

    if not parsed:
        return {
            "verdict": "VACUOUS",
            "passed": True,
            "checked_count": 0,
            "results": [],
            "findings": [],
            "warnings": [],
        }

    results: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for spec in parsed:
        computed = _safe_eval_formula(spec.formula, spec.inputs)
        eff_tol = max(spec.tolerance, spec.relative_tolerance * max(abs(computed), 1e-12))
        diff = abs(computed - spec.reported_value)
        matched = diff <= eff_tol
        results.append(
            {
                "key": spec.key,
                "computed_value": round(computed, 6),
                "reported_value": spec.reported_value,
                "abs_diff": round(diff, 6),
                "tolerance": eff_tol,
                "matched": matched,
                "test_label": spec.test_label,
            }
        )
        if not matched:
            findings.append(
                DriftFinding(
                    code="DERIVED_NUMBER_MISMATCH",
                    key=spec.key,
                    document="derived_registry",
                    message=(
                        f"Derived number '{spec.key}': formula '{spec.formula}' yields {computed:.4g} {spec.unit}, "
                        f"contradicting reported {spec.reported_value} (tol={eff_tol:.4g})."
                    ),
                    expected=round(computed, 6),
                    found=spec.reported_value,
                ).to_dict()
            )
        if spec.requires_test_label and not spec.test_label.strip():
            findings.append(
                DriftFinding(
                    code="MISSING_STAT_TEST_LABEL",
                    key=spec.key,
                    document="derived_registry",
                    message=f"Derived statistical output '{spec.key}' must declare which statistical test produced it (e.g. joint-significance vs Sobel).",
                    expected="non-empty test_label",
                    found="",
                ).to_dict()
            )
        if spec.cross_source_range is not None:
            lo, hi = min(spec.cross_source_range), max(spec.cross_source_range)
            if lo > 0 and (hi / lo) >= 10.0:
                warnings.append(
                    {
                        "code": "WIDE_CROSS_SOURCE_RANGE_NOTE",
                        "key": spec.key,
                        "range": [lo, hi],
                        "ratio": round(hi / lo, 2),
                        "message": f"Published sources for '{spec.key}' span {lo:g} to {hi:g} ({hi/lo:.1f}-fold); disclose full range alongside any representative value.",
                    }
                )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": len(parsed),
        "finding_count": len(findings),
        "results": results,
        "findings": findings,
        "warnings": warnings,
    }


def validate_batch_partition_ledger(
    declared_total: int,
    buckets: Mapping[str, Sequence[Any]],
    *,
    expected_ids: Optional[Sequence[Any]] = None,
    tool_citation_cap: Optional[int] = None,
    schema_items: Optional[Sequence[Mapping[str, Any]]] = None,
    id_key: str = "id",
    fail_on_schema_error: bool = False,
) -> dict[str, Any]:
    """Validate batch partition arithmetic (sum == declared_total), coverage, overlaps, cap & schema IDs."""
    findings: list[dict[str, Any]] = []
    bucket_counts = {str(k): len(list(v)) for k, v in (buckets or {}).items()}
    partition_sum = sum(bucket_counts.values())

    if partition_sum != int(declared_total):
        findings.append(
            DriftFinding(
                code="PARTITION_SUM_MISMATCH",
                key="batch_partition",
                document="batch_ledger",
                message=f"Partition buckets {bucket_counts} sum to {partition_sum}, != declared total {declared_total}.",
                expected=declared_total,
                found=partition_sum,
            ).to_dict()
        )

    seen_in_bucket: dict[str, list[str]] = {}
    all_allocated: list[str] = []
    for b_name, items in (buckets or {}).items():
        for raw_item in items:
            s_id = str(raw_item).strip()
            all_allocated.append(s_id)
            seen_in_bucket.setdefault(s_id, []).append(str(b_name))

    overlaps = {item: bs for item, bs in seen_in_bucket.items() if len(bs) > 1}
    if overlaps:
        findings.append(
            DriftFinding(
                code="PARTITION_OVERLAP",
                key="batch_partition",
                document="batch_ledger",
                message=f"Item(s) appear in multiple partition buckets: {overlaps}.",
                expected="disjoint buckets",
                found=overlaps,
            ).to_dict()
        )

    unallocated: list[str] = []
    unexpected: list[str] = []
    if expected_ids is not None:
        exp_list = [str(x).strip() for x in expected_ids]
        exp_set = set(exp_list)
        alloc_set = set(all_allocated)
        unallocated = [x for x in exp_list if x not in alloc_set]
        unexpected = sorted(alloc_set - exp_set)
        if unallocated:
            findings.append(
                DriftFinding(
                    code="UNALLOCATED_IDS",
                    key="batch_partition",
                    document="batch_ledger",
                    message=f"Expected item IDs missing from every partition bucket: {unallocated}.",
                    expected=len(exp_list),
                    found=unallocated,
                ).to_dict()
            )
        if unexpected:
            findings.append(
                DriftFinding(
                    code="UNEXPECTED_IDS",
                    key="batch_partition",
                    document="batch_ledger",
                    message=f"Unexpected IDs present in buckets outside expected scope: {unexpected}.",
                    expected=exp_list,
                    found=unexpected,
                ).to_dict()
            )

    if tool_citation_cap is not None and int(declared_total) > int(tool_citation_cap):
        findings.append(
            DriftFinding(
                code="EXCEEDS_TOOL_CITATION_CAP",
                key="tool_citation_cap",
                document="batch_ledger",
                message=f"Batch size {declared_total} exceeds tool cap of {tool_citation_cap}; split before running.",
                expected=tool_citation_cap,
                found=declared_total,
            ).to_dict()
        )

    unresolvable_rows: list[int] = []
    if schema_items is not None:
        for r_idx, row in enumerate(schema_items):
            if not isinstance(row, Mapping) or not str(row.get(id_key) or "").strip():
                unresolvable_rows.append(r_idx)
        if unresolvable_rows:
            msg = f"Schema items at row index(es) {unresolvable_rows} lack required '{id_key}' key."
            if fail_on_schema_error:
                raise ValueError(msg)
            findings.append(
                DriftFinding(
                    code="UNRESOLVABLE_SCHEMA_ID",
                    key=id_key,
                    document="schema_items",
                    message=msg,
                    expected=f"non-empty '{id_key}' on every row",
                    found=unresolvable_rows,
                ).to_dict()
            )

    verdict: TriStateVerdict = "FAIL" if findings else ("VACUOUS" if declared_total == 0 and not bucket_counts else "PASS")
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "declared_total": int(declared_total),
        "partition_sum": partition_sum,
        "bucket_counts": bucket_counts,
        "unallocated_ids": unallocated,
        "unexpected_ids": unexpected,
        "overlaps": overlaps,
        "unresolvable_schema_rows": unresolvable_rows,
        "finding_count": len(findings),
        "findings": findings,
    }
