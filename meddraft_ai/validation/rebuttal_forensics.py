"""Point-by-Point Peer-Review Rebuttal Auditor, Diff Verifier, and DOCX/MD Exporter.

Parses multi-reviewer comment blocks into sub-asks, verifies 100% response coverage,
verbatim reviewer quotes, valid revision section locators, and actual diff-verified
manuscript changes between baseline and revised manuscripts, exporting formatted
``rebuttal_letter.md``, ``rebuttal_letter.docx``, and ``rebuttal_audit.json``.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from docx import Document
from docx.shared import Pt, RGBColor

from meddraft_ai.core.safe_ops import normalize_scientific_text

_REVIEWER_HDR_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(Reviewer\s*#?\s*\d+|Editor)\b.*$", re.IGNORECASE)
_ITEM_START_RE = re.compile(
    r"^\s*(?:Comment\s+|Major\s+|Minor\s+|Point\s+)?(?:(\d+(?:\.\d+)+)[.):\]]?|(\d+)[.):\]])\s+(.+)$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")


def parse_reviewer_comments(raw_text: str) -> list[dict[str, Any]]:
    """Parse raw peer-review text into structured sub-ask entries preserving verbatim wording."""
    text = (raw_text or "").strip()
    if not text:
        return []

    current_reviewer = "Reviewer 1"
    items: list[dict[str, Any]] = []
    cur_id: Optional[str] = None
    cur_buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_id
        if cur_id is not None and cur_buf:
            verbatim = "\n".join(cur_buf).strip()
            items.append(
                {
                    "comment_id": f"{current_reviewer.replace(' ', '')}_{cur_id}",
                    "reviewer": current_reviewer,
                    "item_number": cur_id,
                    "verbatim_comment": verbatim,
                }
            )
        cur_id = None
        cur_buf.clear()

    for line in text.splitlines():
        rm = _REVIEWER_HDR_RE.match(line)
        if rm and not _ITEM_START_RE.match(line):
            _flush()
            current_reviewer = re.sub(r"\s+", " ", rm.group(1).replace("#", "")).strip()
            continue

        im = _ITEM_START_RE.match(line)
        if im:
            _flush()
            cur_id = im.group(1) or im.group(2)
            cur_buf.append(im.group(3).strip())
        elif line.strip():
            if cur_id is not None:
                cur_buf.append(line.strip())
            else:
                # Fallback unlabeled single comment block
                cur_id = f"C{len(items) + 1}"
                cur_buf.append(line.strip())

    _flush()
    return items


def _extract_headings(markdown_text: str) -> list[str]:
    return [m.group(2).strip() for m in _HEADING_RE.finditer(markdown_text or "")]


def _added_lines_between(baseline: str, revised: str) -> list[str]:
    base_lines = (baseline or "").splitlines()
    rev_lines = (revised or "").splitlines()
    diff = difflib.ndiff(base_lines, rev_lines)
    return [ln[2:].strip() for ln in diff if ln.startswith("+ ") and ln[2:].strip()]


def audit_and_export_rebuttal(
    reviewer_comments_or_path: str | Path | Sequence[Mapping[str, Any]],
    responses_or_path: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    baseline_manuscript: str | Path,
    revised_manuscript: str | Path,
    output_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Audit rebuttal completeness + diff-verify quoted manuscript edits and export MD/DOCX/JSON.

    ``responses`` entries support keys:
    - ``comment_id`` (matching parsed item ``comment_id`` or ``item_number``)
    - ``quoted_comment`` (optional explicit verbatim repeat of reviewer prompt)
    - ``response`` (author reply prose)
    - ``action_taken`` (e.g., ``revised``, ``no_change``, ``new_analysis``)
    - ``section_locator`` (target heading / section in ``revised_manuscript``)
    - ``revised_quote`` (verbatim snippet claimed to exist in revised manuscript diff)
    """
    if isinstance(reviewer_comments_or_path, (str, Path)) and not isinstance(reviewer_comments_or_path, list):
        if isinstance(reviewer_comments_or_path, Path) or (
            "\n" not in reviewer_comments_or_path and Path(reviewer_comments_or_path).is_file()
        ):
            parsed_comments = parse_reviewer_comments(
                Path(reviewer_comments_or_path).read_text(encoding="utf-8-sig")
            )
        else:
            parsed_comments = parse_reviewer_comments(str(reviewer_comments_or_path))
    else:
        parsed_comments = [dict(c) for c in reviewer_comments_or_path]

    if isinstance(responses_or_path, (str, Path)) and not isinstance(responses_or_path, (list, dict)):
        raw_resp = json.loads(Path(responses_or_path).read_text(encoding="utf-8-sig"))
    else:
        raw_resp = responses_or_path

    resp_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw_resp, Mapping):
        if "responses" in raw_resp and isinstance(raw_resp["responses"], list):
            for entry in raw_resp["responses"]:
                if isinstance(entry, Mapping):
                    cid = str(entry.get("comment_id") or "").strip()
                    if cid:
                        resp_by_id[cid] = dict(entry)
        else:
            for k, v in raw_resp.items():
                if isinstance(v, Mapping):
                    resp_by_id[str(k)] = dict(v)
                else:
                    resp_by_id[str(k)] = {"response": str(v)}
    elif isinstance(raw_resp, list):
        for entry in raw_resp:
            if isinstance(entry, Mapping):
                cid = str(entry.get("comment_id") or "").strip()
                if cid:
                    resp_by_id[cid] = dict(entry)

    base_txt = (
        Path(baseline_manuscript).read_text(encoding="utf-8-sig")
        if isinstance(baseline_manuscript, Path)
        or (isinstance(baseline_manuscript, str) and "\n" not in baseline_manuscript and Path(baseline_manuscript).is_file())
        else str(baseline_manuscript or "")
    )
    rev_txt = (
        Path(revised_manuscript).read_text(encoding="utf-8-sig")
        if isinstance(revised_manuscript, Path)
        or (isinstance(revised_manuscript, str) and "\n" not in revised_manuscript and Path(revised_manuscript).is_file())
        else str(revised_manuscript or "")
    )

    rev_norm = normalize_scientific_text(rev_txt)
    base_norm = normalize_scientific_text(base_txt)
    headings = _extract_headings(rev_txt)
    headings_low = [h.lower() for h in headings]
    added_lines_joined = "\n".join(_added_lines_between(base_norm, rev_norm))

    findings: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for item in parsed_comments:
        cid = str(item.get("comment_id") or "")
        item_num = str(item.get("item_number") or "")
        verbatim = str(item.get("verbatim_comment") or "")
        reply = resp_by_id.get(cid) or resp_by_id.get(item_num) or {}

        resp_txt = str(reply.get("response") or "").strip()
        if not resp_txt:
            findings.append(
                {
                    "code": "MISSING_SUB_ASK_RESPONSE",
                    "comment_id": cid,
                    "message": f"No author response recorded for {cid}.",
                }
            )

        quoted_comment = str(reply.get("quoted_comment") or "").strip()
        if quoted_comment and normalize_scientific_text(quoted_comment) != normalize_scientific_text(verbatim):
            findings.append(
                {
                    "code": "UNVERIFIED_VERBATIM_QUOTE",
                    "comment_id": cid,
                    "message": f"Response quoted_comment for {cid} does not match verbatim reviewer comment.",
                }
            )

        locator = str(reply.get("section_locator") or "").strip()
        action = str(reply.get("action_taken") or "revised").strip().lower()
        if locator and action != "no_change":
            loc_clean = re.sub(r"^section\s+['\"]?|['\"]?(?:,\s*¶\d+)?$", "", locator, flags=re.IGNORECASE).strip().lower()
            if headings_low and not any(loc_clean in h or h in loc_clean for h in headings_low):
                findings.append(
                    {
                        "code": "INVALID_REVISION_LOCATOR",
                        "comment_id": cid,
                        "locator": locator,
                        "message": f"Locator '{locator}' for {cid} does not match any heading in revised manuscript.",
                    }
                )

        rev_quote = str(reply.get("revised_quote") or reply.get("quoted_revision") or "").strip()
        quote_diff_verified = True
        if rev_quote:
            rq_norm = normalize_scientific_text(rev_quote)
            if rq_norm not in rev_norm:
                quote_diff_verified = False
                findings.append(
                    {
                        "code": "UNVERIFIED_QUOTED_CHANGE",
                        "comment_id": cid,
                        "revised_quote": rev_quote,
                        "message": f"Quoted revision for {cid} not found verbatim in revised manuscript.",
                    }
                )
            elif rq_norm in base_norm and rq_norm not in added_lines_joined:
                quote_diff_verified = False
                findings.append(
                    {
                        "code": "NO_ACTUAL_DIFF_FOR_QUOTED_REVISION",
                        "comment_id": cid,
                        "revised_quote": rev_quote,
                        "message": f"Quoted revision for {cid} already existed identically in baseline manuscript.",
                    }
                )

        rows.append(
            {
                "comment_id": cid,
                "reviewer": item.get("reviewer", "Reviewer 1"),
                "verbatim_comment": verbatim,
                "response": resp_txt,
                "action_taken": action,
                "section_locator": locator or "N/A",
                "revised_quote": rev_quote,
                "diff_verified": quote_diff_verified,
            }
        )

    verdict = "FAIL" if findings else ("VACUOUS" if not parsed_comments else "PASS")
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "verdict": verdict,
        "passed": verdict != "FAIL",
        "total_comments": len(parsed_comments),
        "finding_count": len(findings),
        "findings": findings,
        "items": rows,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        audit_json = out_p / "rebuttal_audit.json"
        md_path = out_p / "rebuttal_letter.md"
        docx_path = out_p / "rebuttal_letter.docx"

        md_lines = [
            "# Response to Reviewers",
            "",
            f"All {len(rows)} reviewer comments are addressed point-by-point below.",
            "",
        ]
        doc = Document()
        h = doc.add_heading("Response to Reviewers", level=1)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        doc.add_paragraph(f"Point-by-point rebuttal covering {len(rows)} comment(s).")

        for row in rows:
            md_lines.extend(
                [
                    f"## {row['comment_id']} ({row['reviewer']})",
                    f"**Reviewer Comment (Verbatim):** {row['verbatim_comment']}",
                    "",
                    f"**Author Response:** {row['response']}",
                    "",
                    f"**Location:** {row['section_locator']}",
                ]
            )
            if row["revised_quote"]:
                md_lines.append(f"**Quoted Revision:** \"{row['revised_quote']}\"")
            md_lines.append("")

            doc.add_heading(f"{row['comment_id']} ({row['reviewer']})", level=2)
            p_c = doc.add_paragraph()
            r1 = p_c.add_run("Reviewer Comment: ")
            r1.bold = True
            p_c.add_run(row["verbatim_comment"])

            p_a = doc.add_paragraph()
            r2 = p_a.add_run("Author Response: ")
            r2.bold = True
            p_a.add_run(row["response"])

            p_loc = doc.add_paragraph(f"Location: {row['section_locator']}")
            for r in p_loc.runs:
                r.font.size = Pt(9.5)
            if row["revised_quote"]:
                p_q = doc.add_paragraph(f"Quoted Revision: \"{row['revised_quote']}\"")
                for r in p_q.runs:
                    r.italic = True

        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        doc.save(docx_path)
        audit_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        result["rebuttal_md_path"] = str(md_path)
        result["rebuttal_docx_path"] = str(docx_path)
        result["audit_json_path"] = str(audit_json)

    return result


__all__ = [
    "parse_reviewer_comments",
    "audit_and_export_rebuttal",
]
