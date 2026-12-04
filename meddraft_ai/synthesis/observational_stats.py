"""Deterministic validator and Markdown formatter for observational statistics JSON.

Used by the ``observational-stats-writer`` prompt pack before any prose is
drafted. Python owns every number: the LLM receives pre-rendered tables and a
validation report, never raw arithmetic to perform.

Expected input shape (all keys optional except where noted)::

    {
      "table1": {
        "groups": ["Exposed", "Unexposed"],
        "group_n": {"Exposed": 120, "Unexposed": 180},
        "variables": [
          {"name": "Age (years)", "type": "continuous", "distribution": "normal",
           "summary": {"Exposed": {"mean": 41.2, "sd": 9.8},
                       "Unexposed": {"mean": 39.5, "sd": 10.1}},
           "test": "t-test", "p_value": 0.14},
          {"name": "Sex", "type": "categorical",
           "levels": [{"level": "Female",
                       "counts": {"Exposed": {"n": 70, "pct": 58.3},
                                  "Unexposed": {"n": 95, "pct": 52.8}}}],
           "test": "chi-square", "p_value": 0.35}
        ]
      },
      "regressions": [
        {"model": "multivariable", "outcome": "Poor oral health",
         "effect_measure": "aOR", "n": 300, "adjusted_for": ["Age", "Sex"],
         "terms": [{"variable": "Smoking", "level": "Current",
                    "reference": "Never", "estimate": 2.10,
                    "ci_lower": 1.31, "ci_upper": 3.36,
                    "p_value": 0.002, "vif": 1.4}]}
      ]
    }

Reference categories are rendered exactly as supplied. The module never
inverts a ratio or swaps level and reference; :func:`detect_reference_flips`
flags drafts that report the reciprocal of a supplied estimate.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

RATIO_MEASURES: frozenset[str] = frozenset({"OR", "AOR", "RR", "ARR", "PR", "APR", "HR", "AHR", "IRR", "AIRR"})
DIFFERENCE_MEASURES: frozenset[str] = frozenset({"BETA", "B", "MD", "COEF", "COEFFICIENT", "B_UNSTD", "STD_BETA"})
ADJUSTED_RATIO_MEASURES: frozenset[str] = frozenset({"AOR", "ARR", "APR", "AHR", "AIRR"})

_NORMAL_TESTS = {"t-test", "t test", "welch", "welch t-test", "anova", "one-way anova", "student t-test"}
_SKEWED_TESTS = {"mann-whitney", "mann-whitney u", "wilcoxon rank-sum", "kruskal-wallis", "wilcoxon"}
_CATEGORICAL_TESTS = {"chi-square", "chi-squared", "pearson chi-square", "fisher", "fisher exact", "fisher's exact", "mcnemar"}

VIF_WARN_THRESHOLD = 5.0
VIF_ERROR_THRESHOLD = 10.0
PCT_TOLERANCE = 1.5  # percentage points allowed for rounding when summing levels


@dataclass
class StatsFinding:
    severity: str  # "error" | "warning"
    code: str
    location: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "code": self.code, "location": self.location, "message": self.message}


@dataclass
class ObservationalStatsReport:
    findings: list[StatsFinding] = field(default_factory=list)

    @property
    def errors(self) -> list[StatsFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[StatsFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def add(self, severity: str, code: str, location: str, message: str) -> None:
        self.findings.append(StatsFinding(severity, code, location, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def format_p_value(p: Any) -> str:
    """APA 7th p-value: no leading zero, ``< .001`` floor, exact otherwise."""
    if not _is_number(p):
        return "NR"
    p = float(p)
    if p < 0.001:
        return "< .001"
    text = f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
    return "= " + text.lstrip("0") if text.startswith("0") else "= " + text


def _fmt(value: Any, digits: int = 2) -> str:
    if not _is_number(value):
        return "NR"
    return f"{float(value):.{digits}f}"


def _p_cell(p: Any) -> str:
    formatted = format_p_value(p)
    return formatted[2:] if formatted.startswith("= ") else formatted


def _norm_measure(measure: Any) -> str:
    return str(measure or "").strip().upper().replace(" ", "_")


def _test_key(test: Any) -> str:
    return str(test or "").strip().lower().replace("’", "'")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_table1(table1: Mapping[str, Any], report: ObservationalStatsReport) -> None:
    groups = list(table1.get("groups") or [])
    group_n = dict(table1.get("group_n") or {})
    if not groups:
        report.add("error", "T1_NO_GROUPS", "table1", "Table 1 must declare its comparison groups.")
    for var in table1.get("variables") or []:
        name = str(var.get("name") or "?")
        loc = f"table1.{name}"
        vtype = str(var.get("type") or "").lower()
        test = _test_key(var.get("test"))
        p = var.get("p_value")
        if p is not None and (not _is_number(p) or not 0.0 <= float(p) <= 1.0):
            report.add("error", "P_OUT_OF_RANGE", loc, f"p-value {p!r} is not within [0, 1].")

        if vtype == "continuous":
            dist = str(var.get("distribution") or "").lower()
            for grp, summ in (var.get("summary") or {}).items():
                summ = summ or {}
                has_mean = "mean" in summ
                has_median = "median" in summ
                if dist == "normal" and not has_mean:
                    report.add("error", "T1_SUMMARY_MISMATCH", f"{loc}.{grp}", "Normally distributed variable must be summarised as mean (SD).")
                if dist in {"skewed", "non-normal", "nonnormal"} and not has_median:
                    report.add("error", "T1_SUMMARY_MISMATCH", f"{loc}.{grp}", "Skewed variable must be summarised as median (IQR).")
                if has_mean and _is_number(summ.get("sd")) and float(summ["sd"]) < 0:
                    report.add("error", "T1_NEGATIVE_SD", f"{loc}.{grp}", "Standard deviation cannot be negative.")
                if has_median and _is_number(summ.get("q1")) and _is_number(summ.get("q3")):
                    q1, med, q3 = float(summ["q1"]), float(summ["median"]), float(summ["q3"])
                    if not q1 <= med <= q3:
                        report.add("error", "T1_IQR_ORDER", f"{loc}.{grp}", f"IQR bounds must bracket the median (Q1={q1}, median={med}, Q3={q3}).")
            if test:
                if dist == "normal" and test in _SKEWED_TESTS:
                    report.add("warning", "T1_TEST_MISMATCH", loc, f"Non-parametric test '{test}' used for a normally distributed variable.")
                if dist in {"skewed", "non-normal", "nonnormal"} and test in _NORMAL_TESTS:
                    report.add("error", "T1_TEST_MISMATCH", loc, f"Parametric test '{test}' used for a skewed variable; use Mann-Whitney U or Kruskal-Wallis.")
                if test in _CATEGORICAL_TESTS:
                    report.add("error", "T1_TEST_MISMATCH", loc, f"Categorical test '{test}' used for a continuous variable.")

        elif vtype == "categorical":
            if test and test not in _CATEGORICAL_TESTS:
                report.add("error", "T1_TEST_MISMATCH", loc, f"Test '{test}' is not valid for a categorical variable; use chi-square or Fisher's exact.")
            pct_sums: dict[str, float] = {}
            level_counts: dict[str, list[float]] = {}
            for level in var.get("levels") or []:
                for grp, cell in (level.get("counts") or {}).items():
                    cell = cell or {}
                    n_val, pct = cell.get("n"), cell.get("pct")
                    if _is_number(pct):
                        if not 0.0 <= float(pct) <= 100.0:
                            report.add("error", "T1_IMPOSSIBLE_PCT", f"{loc}.{level.get('level')}.{grp}", f"Percentage {pct} is outside 0-100.")
                        pct_sums[grp] = pct_sums.get(grp, 0.0) + float(pct)
                    if _is_number(n_val):
                        level_counts.setdefault(grp, []).append(float(n_val))
                        total = group_n.get(grp)
                        if _is_number(total) and float(n_val) > float(total):
                            report.add("error", "T1_N_EXCEEDS_GROUP", f"{loc}.{level.get('level')}.{grp}", f"n={n_val} exceeds group N={total}.")
                        if _is_number(total) and float(total) > 0 and _is_number(pct):
                            expected_pct = 100.0 * float(n_val) / float(total)
                            if abs(expected_pct - float(pct)) > 0.6:
                                report.add("error", "T1_PCT_ARITHMETIC", f"{loc}.{level.get('level')}.{grp}", f"{n_val}/{total} = {expected_pct:.1f}%, but {pct}% was reported.")
            complete = bool(var.get("levels_complete", len(var.get("levels") or []) > 1))
            if complete:
                for grp, total_pct in pct_sums.items():
                    if abs(total_pct - 100.0) > PCT_TOLERANCE:
                        report.add("warning", "T1_PCT_SUM", f"{loc}.{grp}", f"Level percentages sum to {total_pct:.1f}%, not 100%.")
            if test.startswith("chi") and _expected_cell_below_five(level_counts, var):
                report.add("warning", "T1_FISHER_RECOMMENDED", loc, "An expected cell count is < 5; Fisher's exact test is recommended over chi-square.")
        elif vtype:
            report.add("warning", "T1_UNKNOWN_TYPE", loc, f"Unknown variable type '{vtype}'.")


def _expected_cell_below_five(level_counts: Mapping[str, list[float]], var: Mapping[str, Any]) -> bool:
    groups = list(level_counts)
    if len(groups) < 2:
        return False
    n_levels = min(len(v) for v in level_counts.values())
    if n_levels < 2 or not bool(var.get("levels_complete", True)):
        return False
    col_tot = [sum(level_counts[g][:n_levels]) for g in groups]
    row_tot = [sum(level_counts[g][i] for g in groups) for i in range(n_levels)]
    grand = sum(col_tot)
    if grand <= 0:
        return False
    return any((r * c) / grand < 5.0 for r in row_tot for c in col_tot)


def _validate_regressions(regressions: Iterable[Mapping[str, Any]], report: ObservationalStatsReport) -> None:
    for idx, model in enumerate(regressions or []):
        mtype = str(model.get("model") or "").lower()
        measure = _norm_measure(model.get("effect_measure"))
        mloc = f"regressions[{idx}]({model.get('outcome', '?')})"
        if mtype not in {"univariable", "multivariable"}:
            report.add("error", "REG_MODEL_TYPE", mloc, "model must be 'univariable' or 'multivariable'.")
        if not measure:
            report.add("error", "REG_NO_MEASURE", mloc, "effect_measure (OR, aOR, beta, PR, RR...) is required.")
        if mtype == "multivariable":
            if not model.get("adjusted_for"):
                report.add("error", "REG_NO_COVARIATES", mloc, "Multivariable model must list adjusted_for covariates.")
            if measure in {"OR", "RR", "PR", "HR", "IRR"}:
                report.add("warning", "REG_UNADJUSTED_LABEL", mloc, f"Multivariable ratio labelled '{measure}'; report as adjusted (a{measure}).")
        if mtype == "univariable" and measure in ADJUSTED_RATIO_MEASURES:
            report.add("error", "REG_ADJUSTED_LABEL_ON_CRUDE", mloc, f"Univariable model cannot report an adjusted measure ('{measure}').")
        is_ratio = measure in RATIO_MEASURES
        for term in model.get("terms") or []:
            tloc = f"{mloc}.{term.get('variable', '?')}:{term.get('level', '')}"
            ref = str(term.get("reference") or "").strip()
            level = str(term.get("level") or "").strip()
            categorical = bool(level) or bool(ref)
            if categorical and not ref:
                report.add("error", "REG_NO_REFERENCE", tloc, "Categorical term must state its explicit reference category.")
            if ref and level and ref.lower() == level.lower():
                report.add("error", "REG_LEVEL_EQUALS_REFERENCE", tloc, "Level and reference category are identical.")
            est, lo, hi, p = term.get("estimate"), term.get("ci_lower"), term.get("ci_upper"), term.get("p_value")
            if not all(_is_number(x) for x in (est, lo, hi)):
                report.add("error", "REG_MISSING_ESTIMATE", tloc, "estimate, ci_lower and ci_upper must all be numeric.")
                continue
            est, lo, hi = float(est), float(lo), float(hi)
            if not lo <= est <= hi:
                report.add("error", "REG_CI_EXCLUDES_ESTIMATE", tloc, f"95% CI [{lo}, {hi}] does not contain the estimate {est}.")
            if is_ratio and (lo <= 0 or est <= 0):
                report.add("error", "REG_NONPOSITIVE_RATIO", tloc, "Ratio measures and their CIs must be > 0.")
            if p is not None:
                if not _is_number(p) or not 0.0 <= float(p) <= 1.0:
                    report.add("error", "P_OUT_OF_RANGE", tloc, f"p-value {p!r} is not within [0, 1].")
                else:
                    null = 1.0 if is_ratio else 0.0
                    ci_excludes_null = lo > null or hi < null
                    p_sig = float(p) < 0.05
                    # Allow a borderline band where rounding of CI bounds blurs the call.
                    borderline = abs(lo - null) < 0.01 or abs(hi - null) < 0.01 or 0.045 <= float(p) <= 0.055
                    if ci_excludes_null != p_sig and not borderline:
                        report.add("error", "REG_P_CI_INCONSISTENT", tloc, f"p {format_p_value(p)} conflicts with 95% CI [{lo}, {hi}] relative to the null ({null:g}).")
            vif = term.get("vif")
            if _is_number(vif):
                if float(vif) >= VIF_ERROR_THRESHOLD:
                    report.add("error", "REG_SEVERE_COLLINEARITY", tloc, f"VIF={vif} >= {VIF_ERROR_THRESHOLD:g}; severe multicollinearity.")
                elif float(vif) >= VIF_WARN_THRESHOLD:
                    report.add("warning", "REG_COLLINEARITY", tloc, f"VIF={vif} >= {VIF_WARN_THRESHOLD:g}; check collinearity.")
            elif mtype == "multivariable":
                report.add("warning", "REG_NO_VIF", tloc, "No VIF reported for multivariable term; collinearity not documented.")


def validate_observational_stats(stats: Mapping[str, Any]) -> ObservationalStatsReport:
    """Validate Table 1 and regression JSON. Never mutates or recomputes the input."""
    report = ObservationalStatsReport()
    if not isinstance(stats, Mapping):
        report.add("error", "INVALID_ROOT", "root", "Stats payload must be a JSON object.")
        return report
    if stats.get("table1"):
        _validate_table1(stats["table1"], report)
    if stats.get("regressions"):
        _validate_regressions(stats["regressions"], report)
    if not stats.get("table1") and not stats.get("regressions"):
        report.add("error", "EMPTY_STATS", "root", "No 'table1' or 'regressions' block supplied.")
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def format_table1_markdown(table1: Mapping[str, Any], title: str = "Table 1. Participant characteristics") -> str:
    groups = list(table1.get("groups") or [])
    group_n = dict(table1.get("group_n") or {})
    header_cells = ["Characteristic"] + [
        f"{g} (n = {group_n[g]})" if g in group_n else str(g) for g in groups
    ] + ["Test", "p"]
    lines = [f"**{title}**", "", "| " + " | ".join(header_cells) + " |", "|" + "---|" * len(header_cells)]
    for var in table1.get("variables") or []:
        name = str(var.get("name") or "?")
        vtype = str(var.get("type") or "").lower()
        test = str(var.get("test") or "")
        p_cell = _p_cell(var.get("p_value"))
        if vtype == "continuous":
            cells = []
            label = name
            for g in groups:
                summ = (var.get("summary") or {}).get(g) or {}
                if "mean" in summ:
                    cells.append(f"{_fmt(summ.get('mean'))} ({_fmt(summ.get('sd'))})")
                    label = f"{name}, mean (SD)"
                elif "median" in summ:
                    cells.append(f"{_fmt(summ.get('median'))} ({_fmt(summ.get('q1'))}–{_fmt(summ.get('q3'))})")
                    label = f"{name}, median (IQR)"
                else:
                    cells.append("NR")
            lines.append("| " + " | ".join([label] + cells + [test, p_cell]) + " |")
        else:
            lines.append("| " + " | ".join([f"{name}, n (%)"] + [""] * len(groups) + [test, p_cell]) + " |")
            for level in var.get("levels") or []:
                cells = []
                for g in groups:
                    cell = (level.get("counts") or {}).get(g) or {}
                    n_val = cell.get("n")
                    n_txt = str(int(n_val)) if _is_number(n_val) and float(n_val).is_integer() else _fmt(n_val, 0)
                    cells.append(f"{n_txt} ({_fmt(cell.get('pct'), 1)})")
                lines.append("| " + " | ".join([f"&nbsp;&nbsp;{level.get('level')}"] + cells + ["", ""]) + " |")
    return "\n".join(lines) + "\n"


def format_regression_markdown(model: Mapping[str, Any], title: str | None = None) -> str:
    measure = str(model.get("effect_measure") or "Estimate")
    mtype = str(model.get("model") or "").lower()
    heading = title or f"{mtype.capitalize()} regression for {model.get('outcome', 'outcome')}"
    lines = [f"**{heading}**", ""]
    has_vif = any(_is_number(t.get("vif")) for t in model.get("terms") or [])
    header = ["Variable", "Level", "Reference", measure, "95% CI", "p"] + (["VIF"] if has_vif else [])
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for term in model.get("terms") or []:
        row = [
            str(term.get("variable") or ""),
            str(term.get("level") or "—"),
            f"{term.get('reference')} (ref)" if term.get("reference") else "—",
            _fmt(term.get("estimate")),
            f"{_fmt(term.get('ci_lower'))}–{_fmt(term.get('ci_upper'))}",
            _p_cell(term.get("p_value")),
        ]
        if has_vif:
            row.append(_fmt(term.get("vif")))
        lines.append("| " + " | ".join(row) + " |")
    notes = []
    if model.get("n") is not None:
        notes.append(f"N = {model.get('n')}")
    if model.get("adjusted_for"):
        notes.append("Adjusted for: " + ", ".join(str(c) for c in model["adjusted_for"]))
    if notes:
        lines += ["", "_" + "; ".join(notes) + "._"]
    return "\n".join(lines) + "\n"


def render_stats_markdown(stats: Mapping[str, Any]) -> str:
    """Render every Table 1 and regression block into Markdown tables."""
    parts: list[str] = []
    if stats.get("table1"):
        parts.append(format_table1_markdown(stats["table1"]))
    for idx, model in enumerate(stats.get("regressions") or [], start=2):
        parts.append(format_regression_markdown(model, title=f"Table {idx}. {str(model.get('model', '')).capitalize()} regression for {model.get('outcome', 'outcome')}"))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Draft checks (reference-group flips)
# ---------------------------------------------------------------------------


def detect_reference_flips(draft_text: str, stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flag ratio estimates whose reciprocal (not the supplied value) appears in the draft.

    A reciprocal near the variable name signals that the writer silently swapped
    the comparison and reference groups.
    """
    flags: list[dict[str, Any]] = []
    text = draft_text or ""
    for model in stats.get("regressions") or []:
        if _norm_measure(model.get("effect_measure")) not in RATIO_MEASURES:
            continue
        for term in model.get("terms") or []:
            est = term.get("estimate")
            if not _is_number(est) or float(est) <= 0:
                continue
            original = f"{float(est):.2f}"
            reciprocal = f"{1.0 / float(est):.2f}"
            if reciprocal == original:
                continue
            var = str(term.get("variable") or "")
            if not var:
                continue
            for match in re.finditer(re.escape(var), text, re.IGNORECASE):
                window = text[match.start(): match.end() + 160]
                if re.search(rf"(?<![\d.]){re.escape(reciprocal)}(?![\d])", window) and original not in window:
                    flags.append(
                        {
                            "variable": var,
                            "level": term.get("level"),
                            "reference": term.get("reference"),
                            "supplied_estimate": original,
                            "reciprocal_found": reciprocal,
                            "context": " ".join(window.split())[:160],
                        }
                    )
                    break
    return flags


def load_stats_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def export_observational_tables(stats: Mapping[str, Any], meta_dir: Path | str) -> tuple[Path, Path]:
    """Write ``meta/observational_tables.md`` and ``meta/observational_stats_validation.json``."""
    meta = Path(meta_dir)
    meta.mkdir(parents=True, exist_ok=True)
    md_path = meta / "observational_tables.md"
    report_path = meta / "observational_stats_validation.json"
    md_path.write_text(render_stats_markdown(stats), encoding="utf-8")
    report_path.write_text(json.dumps(validate_observational_stats(stats).to_dict(), indent=2), encoding="utf-8")
    return md_path, report_path
