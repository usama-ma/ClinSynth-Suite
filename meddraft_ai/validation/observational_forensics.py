"""Phase 5E Guardrails G1, G2, G3, G4, and G8 plus formal JSON Schemas.

Covers typed claim-evidence ledgers, jurisdiction/quantifier/tool-lookup/software
provenance checks (G1), half-ULP and Monte Carlo SE reproduction harness + obs/param
checks (G2), multi-seed Benjamini-Hochberg stochastic-stability gate (G3), typed
group-bound result schemas + groupby predicate verification (G4), and subgroup/collider
inference, exact noncentral-F OLS power, HC3/BP/Shapiro OLS diagnostics, and
sensitivity/scale reliability gates (G8).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
from jsonschema import Draft202012Validator
from scipy import stats as scipy_stats

from meddraft_ai.core.safe_ops import TriStateVerdict, normalize_scientific_text

# ---------------------------------------------------------------------------
# Formal JSON Schemas (Draft 2020-12)
# ---------------------------------------------------------------------------

RESULT_RECORD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "clinsynth/result_record",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "metric_id",
        "definition",
        "predicate_sha",
        "groups",
        "test",
        "seed",
        "b_draws",
        "p",
        "family_id",
        "provenance",
    ],
    "properties": {
        "metric_id": {"type": "string", "minLength": 1},
        "definition": {"type": "string", "minLength": 12},
        "predicate_sha": {"type": "string", "minLength": 1},
        "groups": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "n", "N"],
                "properties": {
                    "label": {"type": "string", "minLength": 1},
                    "n": {"type": "integer", "minimum": 0},
                    "N": {"type": "integer", "minimum": 1},
                },
            },
        },
        "test": {
            "type": "string",
            "enum": ["pearson", "fisher", "mc_perm", "wald", "lr", "welch", "mwu", "ols_t"],
        },
        "seed": {"type": ["integer", "null"]},
        "b_draws": {"type": ["integer", "null"], "minimum": 100000},
        "p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "family_id": {"type": "string", "minLength": 1},
        "provenance": {
            "type": "object",
            "additionalProperties": False,
            "required": ["software", "script_sha", "created_after_data_view"],
            "properties": {
                "software": {"type": "string", "minLength": 1},
                "script_sha": {"type": "string", "minLength": 1},
                "created_after_data_view": {"type": "boolean"},
            },
        },
    },
}

CLAIM_RECORD_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "clinsynth/claim_record",
    "type": "object",
    "additionalProperties": True,
    "required": ["claim_id", "text", "type", "status", "evidence"],
    "properties": {
        "claim_id": {"type": "string", "minLength": 1},
        "text": {"type": "string", "minLength": 1},
        "type": {
            "type": "string",
            "enum": [
                "verified_against",
                "confirmed_by",
                "prespecified",
                "post_hoc",
                "software",
                "external_fact",
                "quantified_robustness",
            ],
        },
        "status": {
            "type": "string",
            "enum": ["SOURCED", "UNSOURCED", "NOT_REPORTED", "THIRD_PARTY_UNVERIFIED"],
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": True,
                "required": ["tool_call_id", "quoted_span"],
                "properties": {
                    "tool_call_id": {"type": "string", "minLength": 1},
                    "quoted_span": {"type": "string", "minLength": 1},
                    "document_id": {"type": "string"},
                    "jurisdiction": {"type": "string"},
                },
            },
        },
        "quantifier": {"type": ["string", "null"], "enum": ["any", "all", "every", "each", None]},
        "n_claimed": {"type": ["integer", "null"], "minimum": 0},
        "n_computed": {"type": ["integer", "null"], "minimum": 0},
        "requested_jurisdiction": {"type": ["string", "null"]},
    },
}

_VALIDATORS = {
    "result_record": Draft202012Validator(RESULT_RECORD_SCHEMA),
    "claim_record": Draft202012Validator(CLAIM_RECORD_SCHEMA),
}


def validate_forensic_schema(
    payload: Mapping[str, Any],
    schema_name: Literal["result_record", "claim_record"],
) -> dict[str, Any]:
    """Validate a dict payload against ``result_record`` or ``claim_record`` JSON Schema."""
    if schema_name not in _VALIDATORS:
        raise ValueError(f"Unknown forensic schema: {schema_name!r}. Use 'result_record' or 'claim_record'.")
    validator = _VALIDATORS[schema_name]
    raw = dict(payload) if isinstance(payload, Mapping) else payload
    errs = sorted(validator.iter_errors(raw), key=lambda e: list(e.path))
    formatted = [
        {
            "path": ".".join(str(p) for p in e.path) or "$",
            "message": e.message,
        }
        for e in errs
    ]
    return {
        "valid": len(formatted) == 0,
        "schema": schema_name,
        "error_count": len(formatted),
        "errors": formatted,
    }


# ---------------------------------------------------------------------------
# G1: Typed Claim-Evidence Ledger, Lookups, Clustering & Software Provenance
# ---------------------------------------------------------------------------


@dataclass
class EvidenceAnchor:
    tool_call_id: str
    quoted_span: str
    document_id: str = ""
    jurisdiction: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tool_call_id": self.tool_call_id,
            "quoted_span": self.quoted_span,
        }
        if self.document_id:
            out["document_id"] = self.document_id
        if self.jurisdiction:
            out["jurisdiction"] = self.jurisdiction
        return out


@dataclass
class TypedClaimRecord:
    claim_id: str
    text: str
    type: Literal[
        "verified_against",
        "confirmed_by",
        "prespecified",
        "post_hoc",
        "software",
        "external_fact",
        "quantified_robustness",
    ]
    status: Literal["SOURCED", "UNSOURCED", "NOT_REPORTED", "THIRD_PARTY_UNVERIFIED"] = "SOURCED"
    evidence: list[EvidenceAnchor] = field(default_factory=list)
    quantifier: Optional[Literal["any", "all", "every", "each"]] = None
    n_claimed: Optional[int] = None
    n_computed: Optional[int] = None
    requested_jurisdiction: Optional[str] = None

    def to_schema_dict(self) -> dict[str, Any]:
        ev_list = [e.to_dict() if isinstance(e, EvidenceAnchor) else dict(e) for e in self.evidence]
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "type": self.type,
            "status": self.status,
            "evidence": ev_list,
            "quantifier": self.quantifier,
            "n_claimed": self.n_claimed,
            "n_computed": self.n_computed,
            "requested_jurisdiction": self.requested_jurisdiction,
        }


@dataclass
class ToolLookupRecord:
    target: str
    status_code: int = 200
    succeeded: bool = True
    error: str = ""
    disclosed_in_report: bool = False


@dataclass
class SoftwareManifestEntry:
    analysis_id: str
    table_or_output: str
    script_path: str
    script_sha256: str
    software: str
    packages: tuple[str, ...] = ()
    is_primary: bool = True


_CLUSTERING_DISMISSAL_RE = re.compile(
    r"\b(?:clustering\s+(?:is|was)\s+(?:not\s+a\s+problem|negligible|minimal|absent)"
    r"|no\s+(?:meaningful\s+|significant\s+)?clustering\s+(?:effect|bias))\b",
    re.IGNORECASE,
)
_OTHER_STAT_SW_RE = re.compile(r"\b(SPSS|SAS|Stata|JASP|Jamovi)\b", re.IGNORECASE)
_PYTHON_PRIMARY_RE = re.compile(
    r"\bPython\b[^.\n]{0,80}\b(scipy|statsmodels|pandas|numpy|primary|computed|regression|model|exact\s+test)",
    re.IGNORECASE,
)
_PYTHON_VERIF_ONLY_RE = re.compile(
    r"\bindependent\s+verification\s+in\s+Python\b|\bverified\s+in\s+Python\b",
    re.IGNORECASE,
)


def _norm_jur(j: str) -> str:
    return re.sub(r"\s+", " ", (j or "").strip()).lower()


def generate_software_provenance_sentence(software_manifest: Sequence[SoftwareManifestEntry | Mapping[str, Any]]) -> str:
    """Deterministically generate a Methods software provenance sentence from execution manifest entries."""
    if not software_manifest:
        return "No execution software manifest entries were recorded."
    by_sw: dict[str, list[str]] = defaultdict(list)
    pkgs: set[str] = set()
    for raw in software_manifest:
        if isinstance(raw, SoftwareManifestEntry):
            sw = raw.software
            out_lbl = raw.table_or_output or raw.analysis_id
            for p in raw.packages:
                pkgs.add(p)
        else:
            sw = str(raw.get("software") or "Unknown")
            out_lbl = str(raw.get("table_or_output") or raw.get("analysis_id") or "analysis")
            for p in (raw.get("packages") or []):
                pkgs.add(str(p))
        if out_lbl not in by_sw[sw]:
            by_sw[sw].append(out_lbl)

    parts = [f"{sw} ({', '.join(outs)})" for sw, outs in by_sw.items()]
    pkg_clause = f" using {', '.join(sorted(pkgs))}" if pkgs else ""
    return f"Statistical analyses were executed in {'; '.join(parts)}{pkg_clause}."


def audit_typed_claims(
    claims: Sequence[TypedClaimRecord | Mapping[str, Any]],
    *,
    manuscript_text: str = "",
    tool_lookups: Sequence[ToolLookupRecord | Mapping[str, Any]] = (),
    software_manifest: Sequence[SoftwareManifestEntry | Mapping[str, Any]] = (),
    clustering_stats: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Enforce G1 claim-evidence ledger, jurisdiction matching, quantifiers, failed lookups, and software provenance."""
    findings: list[dict[str, Any]] = []
    norm_text = normalize_scientific_text(manuscript_text or "")

    def _add(code: str, subject: str, message: str, *, expected: Any = "", found: Any = "") -> None:
        findings.append(
            {
                "code": code,
                "subject": subject,
                "message": message,
                "expected": expected,
                "found": found,
            }
        )

    for pos, raw in enumerate(claims or (), start=1):
        d = raw.to_schema_dict() if isinstance(raw, TypedClaimRecord) else dict(raw)
        cid = str(d.get("claim_id") or f"claim_{pos}")

        schema_res = validate_forensic_schema(d, "claim_record")
        if not schema_res["valid"]:
            _add(
                "CLAIM_SCHEMA_INVALID",
                cid,
                f"Claim '{cid}' failed CLAIM_RECORD_SCHEMA validation: {schema_res['errors'][0]['message']}",
                expected="valid claim_record",
                found=schema_res["errors"],
            )
            continue

        status = str(d.get("status") or "")
        ev_list = list(d.get("evidence") or [])
        if status != "SOURCED" or not ev_list:
            _add(
                "UNSOURCED_CLAIM",
                cid,
                f"Claim '{cid}' ({d.get('type')}) has status='{status}' with {len(ev_list)} evidence anchor(s) and cannot be asserted as verified/sourced.",
                expected="status='SOURCED' with >=1 quoted evidence anchor",
                found={"status": status, "evidence_count": len(ev_list)},
            )

        req_jur = str(d.get("requested_jurisdiction") or "").strip()
        if req_jur and ev_list:
            anchor_jurs = [_norm_jur(str(ev.get("jurisdiction") or "")) for ev in ev_list if str(ev.get("jurisdiction") or "").strip()]
            req_norm = _norm_jur(req_jur)
            if not anchor_jurs or req_norm not in anchor_jurs:
                _add(
                    "JURISDICTION_MISMATCH",
                    cid,
                    f"Claim '{cid}' requires jurisdiction '{req_jur}', but evidence anchors cover {anchor_jurs or ['unspecified']}.",
                    expected=req_jur,
                    found=anchor_jurs,
                )

        quant = d.get("quantifier")
        if quant in {"any", "all", "every", "each"}:
            n_cl = d.get("n_claimed")
            n_comp = d.get("n_computed")
            if n_comp is None or (n_cl is not None and int(n_comp) < int(n_cl)):
                _add(
                    "QUANTIFIER_EXCEEDS_COMPUTED",
                    cid,
                    f"Universal quantifier '{quant}' in claim '{cid}' asserts {n_cl} case(s), exceeding computed coverage ({n_comp}).",
                    expected=f"n_computed >= {n_cl}",
                    found=n_comp,
                )

    for raw_lk in tool_lookups or ():
        lk = (
            raw_lk
            if isinstance(raw_lk, ToolLookupRecord)
            else ToolLookupRecord(
                target=str(raw_lk.get("target") or "unknown"),
                status_code=int(raw_lk.get("status_code", 200) or 200),
                succeeded=bool(raw_lk.get("succeeded", True)),
                error=str(raw_lk.get("error") or ""),
                disclosed_in_report=bool(raw_lk.get("disclosed_in_report", False)),
            )
        )
        if (not lk.succeeded or lk.status_code >= 400) and not lk.disclosed_in_report:
            _add(
                "FAILED_LOOKUP_UNREPORTED",
                lk.target,
                f"Tool lookup for '{lk.target}' failed (status={lk.status_code}) and was omitted from the audit/manuscript.",
                expected="explicit failure disclosure in report",
                found={"status_code": lk.status_code, "error": lk.error},
            )

    if norm_text and _CLUSTERING_DISMISSAL_RE.search(norm_text):
        cs = dict(clustering_stats or {})
        has_stat = cs.get("icc") is not None or cs.get("design_effect") is not None
        if cs.get("crashed") or not has_stat:
            _add(
                "CRASHED_TEST_REPLACED_BY_ASSERTION",
                "clustering",
                "Prose dismisses clustering without a computed ICC or design effect (or after a crashed cluster test).",
                expected="computed icc or design_effect",
                found=cs or "missing",
            )

    if software_manifest and norm_text:
        primary_python = False
        for raw_sw in software_manifest:
            sw = (
                raw_sw.software.lower()
                if isinstance(raw_sw, SoftwareManifestEntry)
                else str(raw_sw.get("software") or "").lower()
            )
            pkgs = (
                [p.lower() for p in raw_sw.packages]
                if isinstance(raw_sw, SoftwareManifestEntry)
                else [str(p).lower() for p in (raw_sw.get("packages") or [])]
            )
            is_prim = raw_sw.is_primary if isinstance(raw_sw, SoftwareManifestEntry) else bool(raw_sw.get("is_primary", True))
            if is_prim and ("python" in sw or any(p in {"scipy", "numpy", "pandas", "statsmodels"} for p in pkgs)):
                primary_python = True
                break

        if primary_python:
            other_m = _OTHER_STAT_SW_RE.search(norm_text)
            if other_m:
                if _PYTHON_VERIF_ONLY_RE.search(norm_text) and not re.search(
                    r"\b(?:primary|composite|regression|monte\s+carlo|grid)\b[^.\n]{0,60}\bPython\b",
                    norm_text,
                    re.IGNORECASE,
                ):
                    _add(
                        "SOFTWARE_PROVENANCE_CONFLICT",
                        "software",
                        f"Manuscript attributes primary analyses to {other_m.group(1)} and relegates Python to 'verification', contradicting primary Python execution manifest.",
                        expected="manifest-generated software provenance",
                        found=other_m.group(0),
                    )
                elif not _PYTHON_PRIMARY_RE.search(norm_text) and "python" not in norm_text.lower():
                    _add(
                        "SOFTWARE_PROVENANCE_CONFLICT",
                        "software",
                        f"Manuscript claims {other_m.group(1)} without disclosing primary Python execution recorded in manifest.",
                        expected="Python declared alongside primary outputs",
                        found=other_m.group(0),
                    )

    total_checked = len(claims or ()) + len(tool_lookups or ()) + (1 if software_manifest or clustering_stats else 0)
    verdict: TriStateVerdict = "FAIL" if findings else ("VACUOUS" if total_checked == 0 else "PASS")
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": total_checked,
        "finding_count": len(findings),
        "findings": findings,
        "provenance_sentence": generate_software_provenance_sentence(software_manifest) if software_manifest else "",
    }


# ---------------------------------------------------------------------------
# G2: Reproduction Harness & Observations-Per-Parameter
# ---------------------------------------------------------------------------


def half_ulp_tolerance(reported_str: str) -> float:
    """Return half of one unit in the last printed decimal place (e.g. '0.83' -> 0.005)."""
    cleaned = normalize_scientific_text(str(reported_str or "")).strip()
    cleaned = re.sub(r"^[<>≤≥=≈\s]+", "", cleaned)
    cleaned = cleaned.rstrip("%*†‡ ")
    if not cleaned:
        raise ValueError("Empty reported_str for half-ULP tolerance calculation.")
    m = re.search(r"(\d+)?\.(\d+)", cleaned)
    if not m:
        return 0.5
    decimals = len(m.group(2))
    return 0.5 * (10.0 ** (-decimals))


def mc_se_tolerance(p: float, b_draws: int, *, z: float = 3.0) -> float:
    """Return Monte Carlo tolerance ± z * sqrt(p*(1-p)/B)."""
    if b_draws <= 0:
        raise ValueError(f"b_draws must be positive, got {b_draws}.")
    p_clamped = min(max(float(p), 0.0), 1.0)
    var = max(p_clamped * (1.0 - p_clamped), 1e-12)
    return float(z) * math.sqrt(var / float(b_draws))


def _parse_reported_float(reported_str: str) -> float:
    cleaned = normalize_scientific_text(str(reported_str or "")).strip()
    cleaned = re.sub(r"^[<>≤≥=≈\s]+", "", cleaned).rstrip("%*†‡ ")
    return float(cleaned)


@dataclass
class ReproductionItem:
    item_id: str
    stat_type: str  # e.g. "or", "ci_low", "ci_high", "p", "mc_p", "beta", "pct"
    reported_str: str
    computed_value: Optional[float]
    b_draws: Optional[int] = None
    hand_typed_match: bool = False
    p_reported_str: Optional[str] = None
    p_computed: Optional[float] = None


@dataclass
class ReproductionHarnessReport:
    verdict: TriStateVerdict = "VACUOUS"
    checked_count: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict != "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "checked_count": self.checked_count,
            "finding_count": len(self.findings),
            "rows": list(self.rows),
            "findings": list(self.findings),
        }


def run_reproduction_harness(
    items: Sequence[ReproductionItem | Mapping[str, Any]],
    *,
    claimed_exact: bool = False,
) -> ReproductionHarnessReport:
    """Reproduce reported statistics programmatically using half-ULP and ±3 SE Monte Carlo tolerances."""
    if not items:
        return ReproductionHarnessReport(verdict="VACUOUS")

    rows: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    for pos, raw in enumerate(items, start=1):
        it = (
            raw
            if isinstance(raw, ReproductionItem)
            else ReproductionItem(
                item_id=str(raw.get("item_id") or f"item_{pos}"),
                stat_type=str(raw.get("stat_type") or "generic"),
                reported_str=str(raw.get("reported_str") or ""),
                computed_value=float(raw["computed_value"]) if raw.get("computed_value") is not None else None,
                b_draws=int(raw["b_draws"]) if raw.get("b_draws") is not None else None,
                hand_typed_match=bool(raw.get("hand_typed_match", False)),
                p_reported_str=str(raw["p_reported_str"]) if raw.get("p_reported_str") is not None else None,
                p_computed=float(raw["p_computed"]) if raw.get("p_computed") is not None else None,
            )
        )

        if it.hand_typed_match:
            findings.append(
                {
                    "code": "HAND_TYPED_MATCH_REJECTED",
                    "item_id": it.item_id,
                    "message": f"Item '{it.item_id}' marked hand_typed_match=True; verification table rows must be code-generated.",
                }
            )

        if it.p_reported_str is not None and it.p_computed is None:
            findings.append(
                {
                    "code": "UNTESTED_PVALUE_COLUMN",
                    "item_id": it.item_id,
                    "message": f"Item '{it.item_id}' reports P='{it.p_reported_str}' with p_computed=None (untested).",
                }
            )

        rep_val = _parse_reported_float(it.reported_str)
        st_low = it.stat_type.strip().lower()
        if st_low in {"mc_p", "mc_perm", "monte_carlo_p"}:
            if not it.b_draws or it.b_draws <= 0:
                findings.append(
                    {
                        "code": "MISSING_MC_DRAWS",
                        "item_id": it.item_id,
                        "message": f"Monte Carlo item '{it.item_id}' requires positive b_draws for SE tolerance.",
                    }
                )
                tol = half_ulp_tolerance(it.reported_str)
            else:
                tol = max(half_ulp_tolerance(it.reported_str), mc_se_tolerance(rep_val, it.b_draws))
        else:
            tol = half_ulp_tolerance(it.reported_str)

        delta: Optional[float] = None
        within_tol = True
        if it.computed_value is not None:
            delta = abs(float(it.computed_value) - rep_val)
            within_tol = delta <= tol + 1e-12
            if not within_tol:
                findings.append(
                    {
                        "code": "REPRODUCTION_TOLERANCE_EXCEEDED",
                        "item_id": it.item_id,
                        "message": (
                            f"Item '{it.item_id}' ({it.stat_type}): reported={it.reported_str}, "
                            f"computed={it.computed_value:.6g}, delta={delta:.6g} > tol={tol:.6g}."
                        ),
                    }
                )
            elif claimed_exact and delta > 1e-12:
                findings.append(
                    {
                        "code": "FALSE_EXACT_REPRODUCTION",
                        "item_id": it.item_id,
                        "message": (
                            f"Item '{it.item_id}' claimed 'reproduces exactly', but computed ({it.computed_value:.6g}) "
                            f"differs from reported ({it.reported_str}) by {delta:.6g}."
                        ),
                    }
                )
        else:
            within_tol = False
            findings.append(
                {
                    "code": "MISSING_COMPUTED_VALUE",
                    "item_id": it.item_id,
                    "message": f"Item '{it.item_id}' lacks a programmatically computed value.",
                }
            )

        if it.p_reported_str is not None and it.p_computed is not None:
            p_rep = _parse_reported_float(it.p_reported_str)
            p_tol = half_ulp_tolerance(it.p_reported_str)
            if st_low in {"mc_p", "mc_perm", "monte_carlo_p"} and it.b_draws and it.b_draws > 0:
                p_tol = max(p_tol, mc_se_tolerance(p_rep, it.b_draws))
            p_delta = abs(float(it.p_computed) - p_rep)
            if p_delta > p_tol + 1e-12:
                findings.append(
                    {
                        "code": "REPRODUCTION_TOLERANCE_EXCEEDED",
                        "item_id": f"{it.item_id}.p",
                        "message": (
                            f"Item '{it.item_id}' P-value: reported={it.p_reported_str}, "
                            f"computed={it.p_computed:.6g}, delta={p_delta:.6g} > tol={p_tol:.6g}."
                        ),
                    }
                )
            elif claimed_exact and p_delta > 1e-12:
                findings.append(
                    {
                        "code": "FALSE_EXACT_REPRODUCTION",
                        "item_id": f"{it.item_id}.p",
                        "message": f"P-value for '{it.item_id}' claimed exact, but delta={p_delta:.6g}.",
                    }
                )

        rows.append(
            {
                "item_id": it.item_id,
                "stat_type": it.stat_type,
                "reported_str": it.reported_str,
                "reported_value": rep_val,
                "computed_value": it.computed_value,
                "tolerance": round(tol, 6),
                "delta": round(delta, 6) if delta is not None else None,
                "within_tolerance": within_tol,
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return ReproductionHarnessReport(
        verdict=verdict,
        checked_count=len(rows),
        rows=rows,
        findings=findings,
    )


def verify_obs_per_parameter(
    n_obs: int,
    n_predictors: int,
    reported_ratio: float,
    *,
    include_intercept: bool = True,
    tolerance: float = 0.2,
) -> dict[str, Any]:
    """Verify observations-per-parameter ratio accounting for the model intercept."""
    if n_predictors <= 0 or n_obs <= 0:
        raise ValueError("n_obs and n_predictors must be positive integers.")
    n_params = int(n_predictors) + (1 if include_intercept else 0)
    true_ratio = float(n_obs) / float(n_params)
    pred_only_ratio = float(n_obs) / float(n_predictors)

    findings: list[dict[str, Any]] = []
    if abs(float(reported_ratio) - true_ratio) > tolerance:
        if include_intercept and abs(float(reported_ratio) - pred_only_ratio) <= tolerance:
            findings.append(
                {
                    "code": "OBS_PER_PARAM_INTERCEPT_OMITTED",
                    "message": (
                        f"Reported {reported_ratio:.1f} obs/param omits the intercept "
                        f"({n_obs}/{n_predictors}={pred_only_ratio:.1f}); true ratio with {n_params} parameters is {true_ratio:.1f}."
                    ),
                    "expected": round(true_ratio, 2),
                    "found": reported_ratio,
                }
            )
        else:
            findings.append(
                {
                    "code": "OBS_PER_PARAM_MISMATCH",
                    "message": (
                        f"Reported {reported_ratio:.1f} obs/param disagrees with true {n_obs}/{n_params} = {true_ratio:.1f}."
                    ),
                    "expected": round(true_ratio, 2),
                    "found": reported_ratio,
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "n_obs": n_obs,
        "n_predictors": n_predictors,
        "n_params": n_params,
        "true_ratio": round(true_ratio, 3),
        "reported_ratio": reported_ratio,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# G3: Stochastic-Stability Gate (Seeded Multi-Seed Monte Carlo + BH)
# ---------------------------------------------------------------------------


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute exact step-up Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, pval = indexed[rank_idx]
        rank = rank_idx + 1
        raw_q = (m * pval) / float(rank)
        running_min = min(running_min, raw_q)
        q_sorted[rank_idx] = min(1.0, running_min)

    out = [0.0] * m
    for (orig_idx, _), q_val in zip(indexed, q_sorted):
        out[orig_idx] = q_val
    return out


@dataclass
class StochasticStabilityReport:
    verdict: Literal["PASS", "FAIL", "BORDERLINE", "VACUOUS"] = "VACUOUS"
    b_draws: int = 0
    n_seeds: int = 0
    n_tests: int = 0
    min_surviving: int = 0
    max_surviving: int = 0
    surviving_by_seed: dict[str, int] = field(default_factory=dict)
    borderline_tests: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict in {"PASS", "BORDERLINE"}

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "passed": self.passed,
        }


def evaluate_stochastic_stability(
    seed_runs: Mapping[Any, Sequence[float]],
    *,
    b_draws: int,
    alpha: float = 0.05,
    min_b_draws: int = 100_000,
    min_seeds: int = 5,
    adjust: Literal["bh", "bonferroni", "none"] = "bh",
    claimed_surviving_count: Optional[int] = None,
    labels: Sequence[str] = (),
) -> StochasticStabilityReport:
    """Audit Monte Carlo multiplicity stability across >=5 fixed seeds and >=1e5 draws."""
    if not seed_runs:
        return StochasticStabilityReport(verdict="VACUOUS", b_draws=b_draws)

    findings: list[dict[str, Any]] = []
    if any(not isinstance(k, int) or isinstance(k, bool) for k in seed_runs):
        findings.append(
            {
                "code": "UNSEEDED_MONTE_CARLO",
                "message": "Every Monte Carlo run must declare an explicit integer RNG seed.",
            }
        )
    if b_draws < min_b_draws:
        findings.append(
            {
                "code": "INSUFFICIENT_MC_DRAWS",
                "message": f"Monte Carlo b_draws={b_draws} is below required minimum {min_b_draws}.",
            }
        )
    if len(seed_runs) < min_seeds:
        findings.append(
            {
                "code": "INSUFFICIENT_SEEDS",
                "message": f"Only {len(seed_runs)} seed(s) supplied; require >= {min_seeds} independent seeds.",
            }
        )

    lengths = {len(list(v)) for v in seed_runs.values()}
    if len(lengths) != 1 or 0 in lengths:
        findings.append(
            {
                "code": "INCONSISTENT_SEED_RUN_LENGTHS",
                "message": f"All seed runs must contain the same non-zero number of tests; got {sorted(lengths)}.",
            }
        )
        return StochasticStabilityReport(
            verdict="FAIL",
            b_draws=b_draws,
            n_seeds=len(seed_runs),
            findings=findings,
        )

    n_tests = next(iter(lengths))
    adj_matrix: list[list[float]] = []
    surv_by_seed: dict[str, int] = {}

    for seed_key, pvals in seed_runs.items():
        p_list = [float(p) for p in pvals]
        if adjust == "bh":
            q_list = benjamini_hochberg(p_list)
        elif adjust == "bonferroni":
            q_list = [min(1.0, p * n_tests) for p in p_list]
        elif adjust == "none":
            q_list = p_list
        else:
            raise ValueError(f"Unsupported adjustment method: {adjust!r}")
        adj_matrix.append(q_list)
        surv_by_seed[str(seed_key)] = sum(1 for q in q_list if q <= alpha)

    min_surv = min(surv_by_seed.values())
    max_surv = max(surv_by_seed.values())

    borderline_tests: list[dict[str, Any]] = []
    for idx in range(n_tests):
        qs = [row[idx] for row in adj_matrix]
        q_lo, q_hi = min(qs), max(qs)
        if q_lo <= alpha < q_hi:
            lbl = labels[idx] if idx < len(labels) else f"test_{idx + 1}"
            borderline_tests.append(
                {
                    "index": idx,
                    "label": lbl,
                    "q_min": round(q_lo, 6),
                    "q_max": round(q_hi, 6),
                }
            )

    flips = bool(borderline_tests) or (min_surv != max_surv)
    if flips and claimed_surviving_count is not None:
        findings.append(
            {
                "code": "BORDERLINE_REPORTED_AS_EXACT_COUNT",
                "message": (
                    f"Surviving count flips between {min_surv} and {max_surv} across seeds "
                    f"(q-range flips threshold alpha={alpha}); cannot report exact count {claimed_surviving_count}."
                ),
            }
        )
    elif not flips and claimed_surviving_count is not None and claimed_surviving_count != min_surv:
        findings.append(
            {
                "code": "SURVIVING_COUNT_MISMATCH",
                "message": f"Claimed surviving count {claimed_surviving_count} disagrees with deterministic multi-seed count {min_surv}.",
            }
        )

    if findings:
        verdict: Literal["PASS", "FAIL", "BORDERLINE", "VACUOUS"] = "FAIL"
    elif flips:
        verdict = "BORDERLINE"
    else:
        verdict = "PASS"

    return StochasticStabilityReport(
        verdict=verdict,
        b_draws=b_draws,
        n_seeds=len(seed_runs),
        n_tests=n_tests,
        min_surviving=min_surv,
        max_surviving=max_surv,
        surviving_by_seed=surv_by_seed,
        borderline_tests=borderline_tests,
        findings=findings,
    )


def _mc_contingency_pvalue(obs: np.ndarray, *, b_draws: int, seed: int) -> float:
    """Fast vectorized exact-marginal Monte Carlo Pearson chi-square permutation P-value."""
    chi2_obs, _, _, expected = scipy_stats.chi2_contingency(obs, correction=False)
    row_sums = obs.sum(axis=1).astype(np.int64)
    col_sums = obs.sum(axis=0).astype(np.int64)
    rng = np.random.default_rng(int(seed))

    n_rows, n_cols = obs.shape
    sim_tables = np.zeros((b_draws, n_rows, n_cols), dtype=np.int64)
    rem_col = np.broadcast_to(col_sums, (b_draws, n_cols)).copy()
    for r_idx in range(n_rows - 1):
        drawn = rng.multivariate_hypergeometric(rem_col[0], int(row_sums[r_idx]), size=b_draws) if r_idx == 0 else np.array(
            [rng.multivariate_hypergeometric(rem_col[d], int(row_sums[r_idx])) for d in range(b_draws)],
            dtype=np.int64,
        )
        sim_tables[:, r_idx, :] = drawn
        rem_col -= drawn
    sim_tables[:, n_rows - 1, :] = rem_col

    exp_safe = np.where(expected > 0, expected, 1.0)
    chi2_sim = np.sum(((sim_tables - expected[None, :, :]) ** 2) / exp_safe[None, :, :], axis=(1, 2))
    return float(np.mean(chi2_sim >= chi2_obs - 1e-12))


def run_seeded_mc_bh_grid(
    tables: Sequence[Sequence[Sequence[int]]],
    *,
    seeds: Sequence[int] = (11, 22, 33, 44, 55),
    b_draws: int = 100_000,
    min_b_draws: int = 100_000,
    min_seeds: int = 5,
    alpha: float = 0.05,
    claimed_surviving_count: Optional[int] = None,
    labels: Sequence[str] = (),
) -> StochasticStabilityReport:
    """Run a seeded Monte Carlo permutation contingency grid across multiple seeds and evaluate BH stability."""
    if not tables:
        return StochasticStabilityReport(verdict="VACUOUS", b_draws=b_draws)
    parsed_tables = [np.asarray(t, dtype=np.int64) for t in tables]
    seed_runs: dict[int, list[float]] = {}
    for s in seeds:
        seed_runs[int(s)] = [_mc_contingency_pvalue(tbl, b_draws=b_draws, seed=int(s) + i * 97) for i, tbl in enumerate(parsed_tables)]
    return evaluate_stochastic_stability(
        seed_runs,
        b_draws=b_draws,
        alpha=alpha,
        min_b_draws=min_b_draws,
        min_seeds=min_seeds,
        adjust="bh",
        claimed_surviving_count=claimed_surviving_count,
        labels=labels,
    )


# ---------------------------------------------------------------------------
# G4: Typed Result Schema, Group-Pair Binding & Proxy Groupby Verification
# ---------------------------------------------------------------------------


@dataclass
class GroupCount:
    label: str
    n: int
    N: int

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "n": int(self.n), "N": int(self.N)}


@dataclass
class TypedResultRecord:
    metric_id: str
    definition: str
    groups: list[GroupCount]
    test: Literal["pearson", "fisher", "mc_perm", "wald", "lr", "welch", "mwu", "ols_t"]
    p: float
    family_id: str
    provenance: dict[str, Any]
    predicate_sha: str = ""
    seed: Optional[int] = None
    b_draws: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.predicate_sha:
            self.predicate_sha = hashlib.sha256(self.definition.encode("utf-8")).hexdigest()[:16]

    def to_schema_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "definition": self.definition,
            "predicate_sha": self.predicate_sha,
            "groups": [g.to_dict() if isinstance(g, GroupCount) else dict(g) for g in self.groups],
            "test": self.test,
            "seed": self.seed,
            "b_draws": self.b_draws,
            "p": float(self.p),
            "family_id": self.family_id,
            "provenance": dict(self.provenance),
        }


def validate_typed_result_records(
    records: Sequence[TypedResultRecord | Mapping[str, Any]],
    *,
    table_pair_claims: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Validate result records against RESULT_RECORD_SCHEMA and detect group-pair/label misattachments."""
    if not records:
        return {"verdict": "VACUOUS", "passed": True, "checked_count": 0, "findings": []}

    findings: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for pos, raw in enumerate(records, start=1):
        d = raw.to_schema_dict() if isinstance(raw, TypedResultRecord) else dict(raw)
        mid = str(d.get("metric_id") or f"metric_{pos}")
        by_id[mid] = d

        sres = validate_forensic_schema(d, "result_record")
        if not sres["valid"]:
            findings.append(
                {
                    "code": "RESULT_SCHEMA_INVALID",
                    "metric_id": mid,
                    "message": f"Metric '{mid}' failed RESULT_RECORD_SCHEMA: {sres['errors'][0]['message']}",
                }
            )
            continue

        for grp in d["groups"]:
            if int(grp["n"]) > int(grp["N"]) or int(grp["N"]) <= 0:
                findings.append(
                    {
                        "code": "INVALID_GROUP_COUNTS",
                        "metric_id": mid,
                        "message": f"Metric '{mid}' group '{grp['label']}' has invalid counts n={grp['n']} / N={grp['N']}.",
                    }
                )

        if d["test"] == "mc_perm" and (d["seed"] is None or d["b_draws"] is None or int(d["b_draws"]) < 100_000):
            findings.append(
                {
                    "code": "UNSEEDED_OR_LOW_B_MC_RESULT",
                    "metric_id": mid,
                    "message": f"mc_perm result '{mid}' requires explicit seed and b_draws >= 100000.",
                }
            )

    for claim in table_pair_claims or ():
        mid = str(claim.get("metric_id") or "")
        rec = by_id.get(mid)
        if rec is None:
            findings.append(
                {
                    "code": "MISSING_TYPED_RECORD_FOR_CELL",
                    "metric_id": mid,
                    "message": f"Table claim references unknown metric_id '{mid}'.",
                }
            )
            continue

        ren_groups = [str(g).strip().lower() for g in (claim.get("rendered_groups") or [])]
        true_groups = [str(g["label"]).strip().lower() for g in rec.get("groups") or []]
        if ren_groups and ren_groups != true_groups:
            findings.append(
                {
                    "code": "GROUP_PAIR_MISATTACHMENT",
                    "metric_id": mid,
                    "message": f"Rendered groups {ren_groups} do not match record arms {true_groups}.",
                }
            )

        ren_lbl = str(claim.get("rendered_label") or "").strip().lower()
        defn_low = str(rec.get("definition") or "").lower()
        # Catch conflating 'all N items' with subset thresholds like '>=12 of 16'
        m_all_ren = re.search(r"\ball\s+(\d+)\b", ren_lbl)
        m_sub_def = re.search(r"(?:>=|≥|at\s+least)\s*(\d+)\s+of\s+(\d+)", defn_low)
        m_all_def = re.search(r"\ball\s+(\d+)\b", defn_low)
        if m_all_ren and m_sub_def:
            findings.append(
                {
                    "code": "LABEL_PREDICATE_MISMATCH",
                    "metric_id": mid,
                    "message": f"Rendered label '{ren_lbl}' states 'all {m_all_ren.group(1)}', contradicting definition '{rec.get('definition')}'.",
                }
            )
        elif m_all_ren and m_all_def and m_all_ren.group(1) != m_all_def.group(1):
            findings.append(
                {
                    "code": "LABEL_PREDICATE_MISMATCH",
                    "metric_id": mid,
                    "message": f"Rendered label '{ren_lbl}' states 'all {m_all_ren.group(1)}', vs definition 'all {m_all_def.group(1)}'.",
                }
            )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "checked_count": len(records),
        "findings": findings,
    }


def validate_groupby_predicate_count(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_col: str,
    distinct_col: str,
    reported_shared_group_count: int,
    reported_multi_distinct_count: Optional[int] = None,
) -> dict[str, Any]:
    """Verify grouped entity counts distinguish shared keys from groups with >1 distinct subject."""
    if not rows:
        return {"verdict": "VACUOUS", "passed": True, "shared_groups": 0, "multi_distinct_groups": 0, "findings": []}

    grouped_vals: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        gval = str(row.get(group_col) or "").strip().lower()
        dval = str(row.get(distinct_col) or "").strip().lower()
        if gval:
            grouped_vals[gval].append(dval)

    shared_groups = sum(1 for vals in grouped_vals.values() if len(vals) > 1)
    multi_distinct = sum(1 for vals in grouped_vals.values() if len({v for v in vals if v}) > 1)
    findings: list[dict[str, Any]] = []

    if reported_shared_group_count != shared_groups:
        findings.append(
            {
                "code": "GROUPBY_COUNT_MISMATCH",
                "message": f"Reported shared '{group_col}' count {reported_shared_group_count} != computed {shared_groups}.",
            }
        )
    if reported_multi_distinct_count is not None and reported_multi_distinct_count != multi_distinct:
        findings.append(
            {
                "code": "PROXY_GROUPBY_MISMATCH",
                "message": (
                    f"Reported groups with >1 distinct '{distinct_col}' is {reported_multi_distinct_count}, "
                    f"but groupby yielded {multi_distinct} (out of {shared_groups} shared groups)."
                ),
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "shared_groups": shared_groups,
        "multi_distinct_groups": multi_distinct,
        "findings": findings,
    }


def render_result_table_markdown(records: Sequence[TypedResultRecord | Mapping[str, Any]]) -> str:
    """Validate typed result records and deterministically render a Markdown summary table."""
    val = validate_typed_result_records(records)
    if not val["passed"]:
        raise ValueError(f"Cannot render invalid result records: {val['findings']}")
    if not records:
        return ""

    lines = [
        "| Metric | Group A (n/N, %) | Group B (n/N, %) | Test | P | Family | Definition |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for raw in records:
        d = raw.to_schema_dict() if isinstance(raw, TypedResultRecord) else dict(raw)
        g0, g1 = d["groups"][0], d["groups"][1]
        pct0 = 100.0 * g0["n"] / g0["N"]
        pct1 = 100.0 * g1["n"] / g1["N"]
        p_str = "< .001" if d["p"] < 0.001 else f"{d['p']:.3f}".lstrip("0")
        lines.append(
            f"| {d['metric_id']} | {g0['label']}: {g0['n']}/{g0['N']} ({pct0:.1f}%) "
            f"| {g1['label']}: {g1['n']}/{g1['N']} ({pct1:.1f}%) | {d['test']} | {p_str} | {d['family_id']} | {d['definition']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# G8: Subgroup / Collider Inference, OLS Power, HC3 Diagnostics & Sensitivity
# ---------------------------------------------------------------------------


@dataclass
class SubgroupStratum:
    label: str
    n: int
    estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float


_AMPLIFICATION_CLAIM_RE = re.compile(
    r"\b(?:amplif(?:y|ies|ied)|attenuat(?:e|es|ed)|stronger\s+(?:in|among)|"
    r"dramatically\s+stronger|conservative|genuinely|genuine\s+and\s+conservative)\b",
    re.IGNORECASE,
)


def audit_subgroup_and_collider_inference(
    *,
    claim_text: str,
    strata: Sequence[SubgroupStratum | Mapping[str, Any]],
    interaction_p: Optional[float] = None,
    stratifier_exposure_p: Optional[float] = None,
    stratifier_exposure_or: Optional[float] = None,
    stratifier_exposure_ci: Optional[tuple[float, float]] = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Block single-stratum subgroup amplification claims without interaction tests or collider checks."""
    findings: list[dict[str, Any]] = []
    parsed_strata = [
        s
        if isinstance(s, SubgroupStratum)
        else SubgroupStratum(
            label=str(s.get("label") or ""),
            n=int(s.get("n", 0)),
            estimate=float(s.get("estimate", 1.0)),
            ci_lower=float(s.get("ci_lower", 0.0)),
            ci_upper=float(s.get("ci_upper", 0.0)),
            p_value=float(s.get("p_value", 1.0)),
        )
        for s in (strata or ())
    ]

    if len(parsed_strata) < 2:
        findings.append(
            {
                "code": "MISSING_COMPLEMENTARY_STRATUM",
                "message": f"Subgroup inference requires >= 2 complementary strata; got {len(parsed_strata)}.",
            }
        )
    if interaction_p is None:
        findings.append(
            {
                "code": "MISSING_INTERACTION_TEST",
                "message": "Subgroup comparison omits the formal exposure-by-stratifier interaction P-value.",
            }
        )
    elif _AMPLIFICATION_CLAIM_RE.search(claim_text or "") and float(interaction_p) >= alpha:
        findings.append(
            {
                "code": "UNSUPPORTED_AMPLIFICATION_CLAIM",
                "message": (
                    f"Claim asserts subgroup amplification/conservatism despite non-significant "
                    f"interaction P={interaction_p:.3f} (>= {alpha})."
                ),
            }
        )

    ci_excludes_one = bool(
        stratifier_exposure_ci is not None
        and (max(stratifier_exposure_ci) < 1.0 or min(stratifier_exposure_ci) > 1.0)
    )
    if (stratifier_exposure_p is not None and float(stratifier_exposure_p) < alpha) or ci_excludes_one:
        findings.append(
            {
                "code": "COLLIDER_STRATIFICATION_BIAS",
                "message": (
                    f"Stratifier is itself predicted by exposure (aOR={stratifier_exposure_or}, "
                    f"p={stratifier_exposure_p}, CI={stratifier_exposure_ci}); conditioning introduces collider bias."
                ),
            }
        )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "strata_count": len(parsed_strata),
        "interaction_p": interaction_p,
        "findings": findings,
    }


def verify_ols_power_claim(
    *,
    n_obs: int,
    n_predictors: int,
    claimed_min_power: float = 0.80,
    f2_values: Sequence[float] = (0.02, 0.05),
    alpha: float = 0.05,
    scope: Literal["single_predictor", "omnibus", "both"] = "both",
) -> dict[str, Any]:
    """Compute exact analytical noncentral-F OLS power for single-predictor and omnibus F-tests."""
    df2 = int(n_obs) - int(n_predictors) - 1
    if df2 <= 0:
        raise ValueError(f"Residual df <= 0 (n_obs={n_obs}, n_predictors={n_predictors}).")

    scopes_to_check = ["single_predictor", "omnibus"] if scope == "both" else [scope]
    computed_grid: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    for sc in scopes_to_check:
        df1 = 1 if sc == "single_predictor" else int(n_predictors)
        fcrit = float(scipy_stats.f.ppf(1.0 - alpha, df1, df2))
        for f2 in f2_values:
            ncp = float(f2) * float(n_obs)
            pwr = float(1.0 - scipy_stats.ncf.cdf(fcrit, df1, df2, ncp))
            computed_grid.append(
                {
                    "scope": sc,
                    "f2": float(f2),
                    "df1": df1,
                    "df2": df2,
                    "power": round(pwr, 4),
                }
            )
            if pwr + 1e-9 < float(claimed_min_power):
                findings.append(
                    {
                        "code": "OVERCLAIMED_STATISTICAL_POWER",
                        "message": (
                            f"OLS {sc} power at f2={f2} (N={n_obs}, k={n_predictors}) is {pwr:.3f} "
                            f"< claimed >= {claimed_min_power:.2f}."
                        ),
                        "scope": sc,
                        "f2": float(f2),
                        "computed_power": round(pwr, 4),
                    }
                )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "n_obs": n_obs,
        "n_predictors": n_predictors,
        "df2": df2,
        "computed_grid": computed_grid,
        "findings": findings,
    }


def compute_ols_diagnostics(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    feature_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute OLS coefficients, HC3 robust SEs/P-values, Breusch-Pagan test, and Shapiro-Wilk residuals test."""
    X_raw = np.asarray(X, dtype=np.float64)
    if X_raw.ndim == 1:
        X_raw = X_raw[:, None]
    y_vec = np.asarray(y, dtype=np.float64).ravel()
    n, k = X_raw.shape
    n_params = k + 1
    df_resid = n - n_params
    if df_resid <= 1:
        raise ValueError(f"Insufficient observations n={n} for {n_params} parameters.")

    X_des = np.column_stack([np.ones(n, dtype=np.float64), X_raw])
    betas, _, _, _ = np.linalg.lstsq(X_des, y_vec, rcond=None)
    resid = y_vec - X_des @ betas

    XtX_inv = np.linalg.pinv(X_des.T @ X_des)
    sigma2 = float((resid @ resid) / float(df_resid))
    se_ols = np.sqrt(np.maximum(np.diag(sigma2 * XtX_inv), 1e-18))
    p_ols = [float(2.0 * scipy_stats.t.sf(abs(b / s), df=df_resid)) for b, s in zip(betas, se_ols)]

    # HC3 leverage-adjusted covariance
    hat = np.sum((X_des @ XtX_inv) * X_des, axis=1)
    denom = np.maximum(1.0 - hat, 1e-6)
    weights_hc3 = (resid / denom) ** 2
    meat_hc3 = X_des.T @ (weights_hc3[:, None] * X_des)
    cov_hc3 = XtX_inv @ meat_hc3 @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))
    p_hc3 = [float(2.0 * scipy_stats.t.sf(abs(b / s), df=df_resid)) for b, s in zip(betas, se_hc3)]

    # Breusch-Pagan (Koenker studentized LM = n * R^2 of resid^2 on X_des)
    e2 = resid ** 2
    e2_centered = e2 - np.mean(e2)
    tss_e2 = float(e2_centered @ e2_centered)
    if tss_e2 > 1e-18:
        bp_beta, _, _, _ = np.linalg.lstsq(X_des, e2, rcond=None)
        e2_hat = X_des @ bp_beta
        r2_bp = max(0.0, min(1.0, float(((e2_hat - np.mean(e2)) @ (e2_hat - np.mean(e2))) / tss_e2)))
        bp_lm = float(n) * r2_bp
        bp_p = float(scipy_stats.chi2.sf(bp_lm, df=k))
    else:
        bp_lm = 0.0
        bp_p = 1.0

    shapiro_stat, shapiro_p = scipy_stats.shapiro(resid)
    names = ["intercept"] + (list(feature_names) if len(feature_names) == k else [f"x{i + 1}" for i in range(k)])

    return {
        "n": int(n),
        "k_predictors": int(k),
        "n_params": int(n_params),
        "obs_per_param": round(float(n) / float(n_params), 3),
        "feature_names": names,
        "betas": [round(float(b), 6) for b in betas],
        "se_ols": [round(float(s), 6) for s in se_ols],
        "p_ols": p_ols,
        "se_hc3": [round(float(s), 6) for s in se_hc3],
        "p_hc3": p_hc3,
        "bp_lm": round(bp_lm, 6),
        "bp_p": bp_p,
        "shapiro_stat": round(float(shapiro_stat), 6),
        "shapiro_p": float(shapiro_p),
    }


def audit_ols_diagnostics_and_sensitivity(
    *,
    diagnostics: Optional[Mapping[str, Any]],
    reported_robust_se: bool = False,
    identified_fragilities: Sequence[str] = (),
    sensitivity_analyses: Sequence[Mapping[str, Any]] = (),
    subscales: Sequence[Mapping[str, Any]] = (),
    min_alpha: float = 0.60,
) -> dict[str, Any]:
    """Audit OLS residual/heteroscedasticity diagnostics, fragility coverage, and scale reliability."""
    findings: list[dict[str, Any]] = []

    if not diagnostics or diagnostics.get("bp_p") is None or diagnostics.get("shapiro_p") is None:
        findings.append(
            {
                "code": "MISSING_OLS_DIAGNOSTICS",
                "message": "OLS model lacks required Breusch-Pagan and Shapiro-Wilk residual diagnostics.",
            }
        )
    else:
        bp_p = float(diagnostics["bp_p"])
        sh_p = float(diagnostics["shapiro_p"])
        if (bp_p < 0.05 or sh_p < 0.05) and not reported_robust_se:
            findings.append(
                {
                    "code": "NONNORMAL_RESIDUALS_NEED_ROBUST_SE",
                    "message": f"OLS diagnostics indicate violation (BP p={bp_p:.4f}, Shapiro p={sh_p:.4f}); report HC3 robust SEs/P-values.",
                }
            )

    covered_frag = {str(s.get("fragility") or s.get("id") or "").strip().lower() for s in (sensitivity_analyses or ())}
    for frag in identified_fragilities or ():
        if str(frag).strip().lower() not in covered_frag:
            findings.append(
                {
                    "code": "MISSING_FRAGILITY_IN_SENSITIVITY",
                    "message": f"Previously identified fragility '{frag}' is omitted from sensitivity_analyses matrix.",
                    "fragility": str(frag),
                }
            )

    for sa in sensitivity_analyses or ():
        if bool(sa.get("decision_flipped", False)) and not bool(sa.get("disclosed_in_signoff", False)):
            findings.append(
                {
                    "code": "UNDISCLOSED_DECISION_FLIP",
                    "message": f"Sensitivity analysis '{sa.get('fragility') or sa.get('id')}' flipped significance without sign-off disclosure.",
                }
            )

    for sub in subscales or ():
        sname = str(sub.get("name") or "subscale")
        if bool(sub.get("has_reverse_coded_items", False)) and not bool(sub.get("reverse_scored_verified", False)):
            findings.append(
                {
                    "code": "UNREVERSED_NEGATIVE_ITEMS",
                    "message": f"Subscale '{sname}' contains negatively worded items not verified as reverse-scored.",
                }
            )
        if bool(sub.get("reported_in_manuscript", True)) and sub.get("cronbach_alpha") is not None:
            alpha_val = float(sub["cronbach_alpha"])
            if alpha_val < min_alpha:
                findings.append(
                    {
                        "code": "LOW_SUBSCALE_RELIABILITY",
                        "message": f"Subscale '{sname}' reported with low reliability alpha={alpha_val:.3f} (< {min_alpha:.2f}); withhold or caveat.",
                    }
                )

    verdict: TriStateVerdict = "FAIL" if findings else "PASS"
    return {
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "finding_count": len(findings),
        "findings": findings,
    }
