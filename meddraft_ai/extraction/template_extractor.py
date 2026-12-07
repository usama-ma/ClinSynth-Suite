"""Template-driven structured data extraction over cached PDF IMRaD chunks.

Runs ``EXTRACTION_MODEL`` against a user-defined JSON or YAML extraction schema
over SHA-256 cached Docling/PDF chunks, verifies verbatim quotes and numeric
tokens deterministically, tags missing items strictly as ``NOT_REPORTED``, and
exports human-review CSVs wired into ``sync-overrides``.
"""

from __future__ import annotations

import asyncio
import csv
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional, Sequence

import yaml
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from meddraft_ai.core.async_runner import (
    resolve_max_concurrency,
    run_bounded_async,
    run_coro_sync,
)
from meddraft_ai.core.llm_client import LLMClient
from meddraft_ai.core.skill_registry import resolve_prompt_path
from .grounding_verifier import GroundingVerifier
from .parse_cache import (
    CachedPDFParse,
    DoclingParseCache,
    render_imrad_chunk,
    resolve_cache_db_path,
)


NOT_REPORTED = "NOT_REPORTED"
_ABSENT_TOKENS = {"", "n/a", "na", "none", "null", "unknown", "not reported", "not_reported", "nr", "-"}

ExtractionFieldType = Literal["string", "number", "enum", "boolean", "list"]
VerificationStatus = Literal[
    "VERIFIED",
    "NOT_REPORTED",
    "UNVERIFIED_QUOTE",
    "NUMERIC_MISMATCH",
    "INVALID_ENUM",
    "TYPE_MISMATCH",
    "HUMAN_VERIFIED",
    "HUMAN_OVERRIDDEN",
]


class TemplateFieldSpec(BaseModel):
    """Single field definition in ``extraction_template.json`` / ``.yaml``."""

    field: str = Field(min_length=1)
    type: ExtractionFieldType = "string"
    help_text: str = ""
    required_anchor: bool = True
    allowed_values: Optional[list[Any]] = None
    target_section: Optional[str] = None


class ExtractionTemplate(BaseModel):
    """Complete user-supplied extraction template schema."""

    template_name: str = "custom_extraction_template"
    version: str = "1.0"
    fields: list[TemplateFieldSpec] = Field(min_length=1)

    @property
    def field_map(self) -> dict[str, TemplateFieldSpec]:
        return {f.field: f for f in self.fields}


class ExtractedCell(BaseModel):
    """Strict per-cell extraction output anchored by verbatim quote and page."""

    field: str
    value: Any = NOT_REPORTED
    verbatim_quote: str = ""
    page: Optional[int] = None
    section: str = ""
    verification_status: VerificationStatus = "NOT_REPORTED"


class _LLMCellOutput(BaseModel):
    field: str
    value: Any = NOT_REPORTED
    verbatim_quote: str = ""
    page: Optional[int] = None
    section: str = ""


class _LLMStudyExtractionBatch(BaseModel):
    cells: list[_LLMCellOutput] = Field(default_factory=list)


class StudyTemplateExtraction(BaseModel):
    """Full verified extraction record for a single study PDF."""

    study_id: str
    pdf_path: str
    pdf_hash: str
    template_name: str
    cells: list[ExtractedCell] = Field(default_factory=list)
    cache_hit: bool = False

    def cell_dict(self) -> dict[str, ExtractedCell]:
        return {c.field: c for c in self.cells}


def load_extraction_template(template_path: Path | str) -> ExtractionTemplate:
    """Load and validate an extraction template from ``.json``, ``.yaml``, or ``.yml``."""
    path = Path(template_path)
    if not path.is_file():
        raise FileNotFoundError(f"Extraction template not found: {path}")
    raw_text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    if isinstance(data, list):
        data = {"fields": data}
    if not isinstance(data, dict):
        raise ValueError(f"Extraction template in {path} must be a mapping or list of fields.")
    return ExtractionTemplate.model_validate(data)


def _is_not_reported_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().lower() in _ABSENT_TOKENS
    if isinstance(val, (list, dict)) and len(val) == 0:
        return True
    return False


def _coerce_typed_value(value: Any, spec: TemplateFieldSpec) -> tuple[Any, Optional[str]]:
    """Coerce raw LLM value into declared schema type; return ``(value, error_status)``."""
    if _is_not_reported_value(value):
        return NOT_REPORTED, "NOT_REPORTED"

    ftype = spec.type
    if ftype == "string":
        coerced = str(value).strip()
        return (coerced if coerced else NOT_REPORTED), (None if coerced else "NOT_REPORTED")

    if ftype == "number":
        if isinstance(value, bool):
            return value, "TYPE_MISMATCH"
        if isinstance(value, (int, float)):
            return value, None
        if isinstance(value, str):
            cleaned = value.replace(",", "").strip()
            try:
                num = float(cleaned)
                return int(num) if num.is_integer() and "." not in cleaned else num, None
            except ValueError:
                tokens = GroundingVerifier.extract_numeric_tokens(cleaned)
                if len(tokens) == 1:
                    raw_tok = tokens[0]
                    num = float(raw_tok)
                    return int(num) if num.is_integer() and "." not in raw_tok else num, None
                return value, "TYPE_MISMATCH"
        return value, "TYPE_MISMATCH"

    if ftype == "boolean":
        if isinstance(value, bool):
            return value, None
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "yes", "1"}:
                return True, None
            if low in {"false", "no", "0"}:
                return False, None
        return value, "TYPE_MISMATCH"

    if ftype == "enum":
        coerced = str(value).strip()
        if spec.allowed_values:
            allowed_strs = [str(v) for v in spec.allowed_values]
            allowed_lower = {s.lower(): orig for s, orig in zip(allowed_strs, spec.allowed_values)}
            if coerced.lower() in allowed_lower:
                return allowed_lower[coerced.lower()], None
            return coerced, "INVALID_ENUM"
        return coerced, None

    if ftype == "list":
        if isinstance(value, list):
            items = [str(x).strip() for x in value if not _is_not_reported_value(x)]
            return (items if items else NOT_REPORTED), (None if items else "NOT_REPORTED")
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(";") if p.strip()]
            if len(parts) <= 1 and "," in value:
                parts = [p.strip() for p in value.split(",") if p.strip()]
            return (parts if parts else NOT_REPORTED), (None if parts else "NOT_REPORTED")
        return value, "TYPE_MISMATCH"

    return value, None


def _verify_quote_in_parsed_pdf(
    quote: str,
    page: Optional[int],
    parsed: CachedPDFParse,
) -> bool:
    clean_q = GroundingVerifier.normalize_text(quote or "")
    if len(clean_q) < 6:
        return False

    candidates: list[str] = []
    if page is not None and page in parsed.page_texts:
        candidates.append(parsed.page_texts[page])
    candidates.append(parsed.full_text())

    for cand in candidates:
        norm_cand = GroundingVerifier.normalize_text(cand)
        if not norm_cand:
            continue
        if clean_q in norm_cand:
            return True
        if fuzz.partial_ratio(clean_q, norm_cand) >= 85.0:
            return True
    return False


def _verify_numeric_tokens(
    value: Any,
    quote: str,
    page: Optional[int],
    parsed: CachedPDFParse,
) -> bool:
    val_tokens = GroundingVerifier.extract_numeric_tokens(str(value))
    if not val_tokens:
        return True
    quote_tokens = set(GroundingVerifier.extract_numeric_tokens(quote or ""))
    page_text = (
        parsed.page_texts.get(page, "")
        if page is not None and parsed.page_texts
        else parsed.full_text()
    )
    page_tokens = set(GroundingVerifier.extract_numeric_tokens(page_text))
    combined = quote_tokens | page_tokens
    return all(tok in combined for tok in val_tokens)


def verify_extracted_cell(
    raw_cell: _LLMCellOutput,
    spec: TemplateFieldSpec,
    parsed: CachedPDFParse,
) -> ExtractedCell:
    """Apply strict deterministic grounding, type, numeric, and enum checks."""
    value, coerce_err = _coerce_typed_value(raw_cell.value, spec)
    if coerce_err == "NOT_REPORTED":
        return ExtractedCell(
            field=spec.field,
            value=NOT_REPORTED,
            verbatim_quote="",
            page=None,
            section=raw_cell.section or spec.target_section or "",
            verification_status="NOT_REPORTED",
        )

    quote = (raw_cell.verbatim_quote or "").strip()
    section = (raw_cell.section or spec.target_section or "").strip()

    if coerce_err in {"TYPE_MISMATCH", "INVALID_ENUM"}:
        return ExtractedCell(
            field=spec.field,
            value=value,
            verbatim_quote=quote,
            page=raw_cell.page,
            section=section,
            verification_status=coerce_err,  # type: ignore[arg-type]
        )

    if spec.required_anchor:
        if not quote or not _verify_quote_in_parsed_pdf(quote, raw_cell.page, parsed):
            return ExtractedCell(
                field=spec.field,
                value=value,
                verbatim_quote=quote,
                page=raw_cell.page,
                section=section,
                verification_status="UNVERIFIED_QUOTE",
            )

    if spec.type == "number" and not _verify_numeric_tokens(value, quote, raw_cell.page, parsed):
        return ExtractedCell(
            field=spec.field,
            value=value,
            verbatim_quote=quote,
            page=raw_cell.page,
            section=section,
            verification_status="NUMERIC_MISMATCH",
        )

    return ExtractedCell(
        field=spec.field,
        value=value,
        verbatim_quote=quote,
        page=raw_cell.page,
        section=section,
        verification_status="VERIFIED",
    )


def _select_chunks_for_template(
    parsed: CachedPDFParse,
    template: ExtractionTemplate,
) -> str:
    """Assemble prioritized IMRaD + page context covering requested template sections."""
    chunks = parsed.imrad_chunks or {}
    wanted_keys: list[str] = []
    section_aliases = {
        "abstract": "abstract_intro",
        "introduction": "abstract_intro",
        "intro": "abstract_intro",
        "abstract_intro": "abstract_intro",
        "methods": "methods",
        "method": "methods",
        "results": "results",
        "result": "results",
        "discussion": "discussion",
        "tables": "tables",
        "table": "tables",
        "figures": "figures",
        "figure": "figures",
    }

    for f in template.fields:
        if f.target_section:
            key = section_aliases.get(f.target_section.strip().lower())
            if key and key not in wanted_keys:
                wanted_keys.append(key)

    for default_key in ("abstract_intro", "methods", "results", "tables", "discussion"):
        if default_key not in wanted_keys:
            wanted_keys.append(default_key)

    blocks: list[str] = []
    for key in wanted_keys:
        text = render_imrad_chunk(chunks.get(key))
        if text:
            blocks.append(f"### IMRaD CHUNK: {key.upper()}\n{text}")

    if parsed.page_texts:
        page_block = "\n\n".join(
            f"[Page {pnum}]\n{txt}" for pnum, txt in sorted(parsed.page_texts.items())
        )
        blocks.append(f"### PAGE-INDEXED SOURCE TEXT\n{page_block}")
    elif not blocks and parsed.markdown:
        blocks.append(parsed.markdown)

    return "\n\n".join(blocks)


def _load_template_extractor_system_prompt() -> str:
    fallback = (
        "You are an evidence synthesis data extractor routed to EXTRACTION_MODEL.\n"
        "Extract ONLY facts explicitly stated in the provided study chunks.\n"
        "RULES:\n"
        "1. NEVER infer, calculate unstated values, or hallucinate missing data.\n"
        "2. If a field is absent or ambiguous, set value to 'NOT_REPORTED', verbatim_quote to '', and page to null.\n"
        "3. Every reported value MUST cite an exact verbatim_quote copied verbatim from the source text, along with integer page number and section name.\n"
        "4. Return strict JSON matching the requested schema."
    )
    prompt_path = resolve_prompt_path("template-extractor", "SKILL.md")
    if prompt_path and prompt_path.is_file():
        return prompt_path.read_text(encoding="utf-8-sig")
    return fallback


class TemplateExtractorSpecialist:
    """Extracts structured per-study tables driven by an ``ExtractionTemplate``."""

    def __init__(
        self,
        template: ExtractionTemplate,
        *,
        llm_client: Optional[LLMClient] = None,
        parse_cache: Optional[DoclingParseCache] = None,
        project_dir: Optional[Path | str] = None,
        parser_fn: Optional[Callable[[Path], dict[str, Any]]] = None,
    ) -> None:
        self.template = template
        self.llm = llm_client or LLMClient(default_stage="extraction")
        self.parse_cache = parse_cache or DoclingParseCache(resolve_cache_db_path(project_dir))
        self.parser_fn = parser_fn
        self._system_prompt = _load_template_extractor_system_prompt()

    def _build_user_prompt(self, study_id: str, parsed: CachedPDFParse) -> str:
        schema_lines = []
        for f in self.template.fields:
            enum_hint = f" | allowed_values={f.allowed_values}" if f.allowed_values else ""
            sec_hint = f" | target_section={f.target_section}" if f.target_section else ""
            schema_lines.append(
                f"- field={f.field!r} | type={f.type}{enum_hint}{sec_hint} | "
                f"required_anchor={f.required_anchor} | help={f.help_text}"
            )
        context = _select_chunks_for_template(parsed, self.template)
        return (
            f"=== STUDY ID: {study_id} ===\n"
            f"=== EXTRACTION TEMPLATE ({self.template.template_name}) ===\n"
            + "\n".join(schema_lines)
            + "\n\nReturn one entry in `cells` for EVERY field listed above.\n\n"
            + context
        )

    def _finalize_batch(
        self,
        raw_batch: _LLMStudyExtractionBatch,
        *,
        study_id: str,
        pdf_path: str,
        parsed: CachedPDFParse,
    ) -> StudyTemplateExtraction:
        by_field = {c.field: c for c in raw_batch.cells}
        verified_cells: list[ExtractedCell] = []
        for spec in self.template.fields:
            raw_cell = by_field.get(spec.field)
            if raw_cell is None:
                verified_cells.append(
                    ExtractedCell(
                        field=spec.field,
                        value=NOT_REPORTED,
                        verbatim_quote="",
                        page=None,
                        section=spec.target_section or "",
                        verification_status="NOT_REPORTED",
                    )
                )
            else:
                verified_cells.append(verify_extracted_cell(raw_cell, spec, parsed))

        return StudyTemplateExtraction(
            study_id=study_id,
            pdf_path=pdf_path,
            pdf_hash=parsed.pdf_hash,
            template_name=self.template.template_name,
            cells=verified_cells,
            cache_hit=parsed.cache_hit,
        )

    def _resolve_parse(
        self,
        path: Path,
        *,
        study_id: str,
        include_supplements: bool = False,
        bundle_dir: Optional[Path | str] = None,
        force_reparse: bool = False,
    ) -> CachedPDFParse:
        if include_supplements:
            from .study_bundle import build_bundled_cached_parse, discover_study_bundles

            root = Path(bundle_dir) if bundle_dir is not None else path.parent
            bundles = discover_study_bundles(root)
            resolved_path = path.resolve()
            match = None
            for b in bundles:
                if b.primary_pdf and b.primary_pdf.resolve() == resolved_path:
                    match = b
                    break
                if b.study_id.lower() == study_id.lower():
                    match = b
                    break
            if match is not None and (match.supplement_paths or match.erratum_paths or match.registry_json is not None):
                return build_bundled_cached_parse(
                    match,
                    parse_cache=self.parse_cache,
                    parser_fn=self.parser_fn,
                    force_reparse=force_reparse,
                )
        return self.parse_cache.get_or_parse(
            path,
            force_reparse=force_reparse,
            parser_fn=self.parser_fn,
        )

    def extract_pdf(
        self,
        pdf_path: Path | str,
        *,
        study_id: Optional[str] = None,
        parsed: Optional[CachedPDFParse] = None,
        force_reparse: bool = False,
        include_supplements: bool = False,
        bundle_dir: Optional[Path | str] = None,
    ) -> StudyTemplateExtraction:
        """Synchronously extract template fields from a single PDF (plus optional supplements)."""
        path = Path(pdf_path)
        sid = study_id or path.stem
        if parsed is None:
            parsed = self._resolve_parse(
                path,
                study_id=sid,
                include_supplements=include_supplements,
                bundle_dir=bundle_dir,
                force_reparse=force_reparse,
            )
        raw_batch = self.llm.query_structured(
            self._system_prompt,
            self._build_user_prompt(sid, parsed),
            _LLMStudyExtractionBatch,
            temperature=0.0,
            stage="extraction",
        )
        return self._finalize_batch(
            raw_batch,
            study_id=sid,
            pdf_path=str(path),
            parsed=parsed,
        )

    async def aextract_pdf(
        self,
        pdf_path: Path | str,
        *,
        study_id: Optional[str] = None,
        parsed: Optional[CachedPDFParse] = None,
        force_reparse: bool = False,
        include_supplements: bool = False,
        bundle_dir: Optional[Path | str] = None,
    ) -> StudyTemplateExtraction:
        """Async extraction over cached Docling IMRaD chunks (plus optional supplements)."""
        path = Path(pdf_path)
        sid = study_id or path.stem
        if parsed is None:
            parsed = self._resolve_parse(
                path,
                study_id=sid,
                include_supplements=include_supplements,
                bundle_dir=bundle_dir,
                force_reparse=force_reparse,
            )

        user_prompt = self._build_user_prompt(sid, parsed)
        aquery_fn = getattr(self.llm, "aquery_structured", None)
        if inspect.iscoroutinefunction(aquery_fn):
            raw_batch = await aquery_fn(
                self._system_prompt,
                user_prompt,
                _LLMStudyExtractionBatch,
                temperature=0.0,
                stage="extraction",
            )
        else:
            raw_batch = await asyncio.to_thread(
                self.llm.query_structured,
                self._system_prompt,
                user_prompt,
                _LLMStudyExtractionBatch,
                temperature=0.0,
                stage="extraction",
            )
        return self._finalize_batch(
            raw_batch,
            study_id=sid,
            pdf_path=str(path),
            parsed=parsed,
        )

    async def aextract_batch(
        self,
        items: Sequence[tuple[str, Path | str]] | Sequence[Path | str],
        *,
        max_concurrency: Optional[int] = None,
        force_reparse: bool = False,
        include_supplements: bool = False,
        bundle_dir: Optional[Path | str] = None,
    ) -> list[StudyTemplateExtraction]:
        """Extract multiple PDFs concurrently under a bounded semaphore.

        Pre-populates / reads the SQLite SHA-256 parse cache sequentially on the
        calling thread before launching bounded async ``EXTRACTION_MODEL`` calls.
        """
        normalized: list[tuple[str, Path]] = []
        for entry in items:
            if isinstance(entry, tuple):
                sid, p = entry
                normalized.append((str(sid), Path(p)))
            else:
                p = Path(entry)
                normalized.append((p.stem, p))

        prepared: list[tuple[str, Path, CachedPDFParse]] = []
        for sid, path in normalized:
            parsed = self._resolve_parse(
                path,
                study_id=sid,
                include_supplements=include_supplements,
                bundle_dir=bundle_dir,
                force_reparse=force_reparse,
            )
            prepared.append((sid, path, parsed))

        limit = resolve_max_concurrency(max_concurrency)

        async def _worker(item: tuple[str, Path, CachedPDFParse]) -> StudyTemplateExtraction:
            sid, path, parsed = item
            return await self.aextract_pdf(path, study_id=sid, parsed=parsed)

        return await run_bounded_async(prepared, _worker, max_concurrency=limit)

    def extract_batch(
        self,
        items: Sequence[tuple[str, Path | str]] | Sequence[Path | str],
        *,
        max_concurrency: Optional[int] = None,
        force_reparse: bool = False,
        include_supplements: bool = False,
        bundle_dir: Optional[Path | str] = None,
    ) -> list[StudyTemplateExtraction]:
        return run_coro_sync(
            self.aextract_batch(
                items,
                max_concurrency=max_concurrency,
                force_reparse=force_reparse,
                include_supplements=include_supplements,
                bundle_dir=bundle_dir,
            )
        )


EXTRACTION_REVIEW_COLUMNS: tuple[str, ...] = (
    "study_id",
    "pdf_path",
    "pdf_hash",
    "template_name",
    "field",
    "field_type",
    "value",
    "verbatim_quote",
    "page",
    "section",
    "verification_status",
    "human_verified",
    "human_override",
    "reviewer_notes",
)


def _format_cell_value_for_csv(val: Any) -> str:
    if isinstance(val, (list, dict)):
        return json.dumps(val, ensure_ascii=False)
    if val is None:
        return NOT_REPORTED
    return str(val)


def export_extraction_review_csv(
    extractions: Iterable[StudyTemplateExtraction],
    csv_path: Path | str,
    *,
    template: Optional[ExtractionTemplate] = None,
) -> Path:
    """Export ``audit_exports/extraction_review.csv`` with ``human_verified`` and ``human_override``."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    field_types = {f.field: f.type for f in template.fields} if template else {}

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXTRACTION_REVIEW_COLUMNS))
        writer.writeheader()
        for study in extractions:
            for cell in study.cells:
                writer.writerow(
                    {
                        "study_id": study.study_id,
                        "pdf_path": study.pdf_path,
                        "pdf_hash": study.pdf_hash,
                        "template_name": study.template_name,
                        "field": cell.field,
                        "field_type": field_types.get(cell.field, "string"),
                        "value": _format_cell_value_for_csv(cell.value),
                        "verbatim_quote": cell.verbatim_quote,
                        "page": "" if cell.page is None else str(cell.page),
                        "section": cell.section,
                        "verification_status": cell.verification_status,
                        "human_verified": "false",
                        "human_override": "",
                        "reviewer_notes": "",
                    }
                )
    return out


def save_extracted_studies_meta(
    extractions: Iterable[StudyTemplateExtraction],
    meta_path: Path | str,
    *,
    locked: bool = False,
) -> Path:
    """Write extracted study payloads to ``projects/<study>/meta/extracted_studies.json``."""
    out = Path(meta_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    study_list = [s.model_dump(mode="json") for s in extractions]
    payload = {
        "schema_version": "1.0",
        "locked": bool(locked),
        "study_count": len(study_list),
        "studies": study_list,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
