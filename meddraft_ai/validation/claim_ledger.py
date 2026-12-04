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

import hashlib
import json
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
    """Authoritative claim ledger entry with provenance & hash lock."""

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

    def __post_init__(self) -> None:
        if self.status not in VALID_CLAIM_STATUSES:
            raise ValueError(
                f"Invalid claim status {self.status!r}. Allowed: {sorted(VALID_CLAIM_STATUSES)}"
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
            )
        else:
            rec = record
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
