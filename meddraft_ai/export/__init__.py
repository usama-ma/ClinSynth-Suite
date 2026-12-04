from .create_docx import create_docx_from_markdown, MarkdownDocxConverter
from .pandoc_converter import convert_markdown_to_docx
from .pandoc_bib_exporter import (
    BibEntry,
    compile_markdown_with_bib,
    entries_from_screening_db,
    entries_from_verified_metadata,
    entries_from_zotero_bib,
    export_manuscript_with_bib,
    extract_pandoc_citation_keys,
    make_citation_key,
    merge_and_deduplicate_entries,
    write_bibtex_file,
)

__all__ = [
    "create_docx_from_markdown",
    "MarkdownDocxConverter",
    "convert_markdown_to_docx",
    "BibEntry",
    "compile_markdown_with_bib",
    "entries_from_screening_db",
    "entries_from_verified_metadata",
    "entries_from_zotero_bib",
    "export_manuscript_with_bib",
    "extract_pandoc_citation_keys",
    "make_citation_key",
    "merge_and_deduplicate_entries",
    "write_bibtex_file",
]
