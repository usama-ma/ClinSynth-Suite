"""
Extraction package public API.

DocumentConverter depends on docling/pypdfium2, which has a known crash on
some Windows Python environments during import. It is guarded here so that
test_pdf.py (which only needs PDFReader) and test_skill_registry.py can
run without the native library loaded.
"""
from .citation_tracker import CitationTracker
from .secondary_citation import (
    SecondaryCitationExtractor,
    SecondaryCitation,
    ContainerSource,
    RootSource,
)
from .evidence import (
    PageEvidence,
    TableEvidence,
    FigureEvidence,
    EvidenceIndex,
)
from .extraction_engine import ExtractionEngine
from .pdf_reader import PDFReader, read_pdf
from .pdf_annotator import PDFAnnotator, highlight_pdf
from .schemas import (
    GroundedField,
    OutcomeMeasure,
    MethodsPassSchema,
    ResultsPassSchema,
    DiscussionPassSchema,
    CrossSectionAudit,
    StudyExtractionSchema,
)
from .semantic_chunker import SemanticDocumentChunker
from .grounding_verifier import GroundingVerifier
from .study_extractor import StudyExtractor
from .parse_cache import (
    CachedPDFParse,
    DoclingParseCache,
    compute_pdf_sha256,
    render_imrad_chunk,
    resolve_cache_db_path,
)
from .template_extractor import (
    NOT_REPORTED,
    ExtractedCell,
    ExtractionTemplate,
    StudyTemplateExtraction,
    TemplateExtractorSpecialist,
    TemplateFieldSpec,
    export_extraction_review_csv,
    load_extraction_template,
    save_extracted_studies_meta,
    verify_extracted_cell,
)
from .study_bundle import (
    StudyEvidenceBundle,
    build_bundled_cached_parse,
    discover_study_bundles,
    resolve_open_access_pdfs,
)

try:
    from .converter import DocumentConverter, ProcessedDocumentBundle
except Exception:  # noqa: BLE001  — native-lib crash guard
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "DocumentConverter could not be imported (docling/pypdfium2 unavailable). "
        "PDF conversion via Docling will be disabled."
    )
    DocumentConverter = None  # type: ignore[assignment,misc]
    ProcessedDocumentBundle = None  # type: ignore[assignment,misc]

__all__ = [
    "DocumentConverter",
    "ProcessedDocumentBundle",
    "CitationTracker",
    "SecondaryCitationExtractor",
    "SecondaryCitation",
    "ContainerSource",
    "RootSource",
    "PageEvidence",
    "TableEvidence",
    "FigureEvidence",
    "EvidenceIndex",
    "ExtractionEngine",
    "PDFReader",
    "read_pdf",
    "PDFAnnotator",
    "highlight_pdf",
    "GroundedField",
    "OutcomeMeasure",
    "MethodsPassSchema",
    "ResultsPassSchema",
    "DiscussionPassSchema",
    "CrossSectionAudit",
    "StudyExtractionSchema",
    "SemanticDocumentChunker",
    "GroundingVerifier",
    "StudyExtractor",
    "CachedPDFParse",
    "DoclingParseCache",
    "compute_pdf_sha256",
    "render_imrad_chunk",
    "resolve_cache_db_path",
    "NOT_REPORTED",
    "ExtractedCell",
    "ExtractionTemplate",
    "StudyTemplateExtraction",
    "TemplateExtractorSpecialist",
    "TemplateFieldSpec",
    "export_extraction_review_csv",
    "load_extraction_template",
    "save_extracted_studies_meta",
    "verify_extracted_cell",
    "StudyEvidenceBundle",
    "build_bundled_cached_parse",
    "discover_study_bundles",
    "resolve_open_access_pdfs",
]
