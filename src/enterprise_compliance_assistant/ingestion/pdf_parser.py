PARSER_VERSION = 2

import re
import hashlib
from pathlib import Path
import torch

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.items.text import TextItem, SectionHeaderItem, ListItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.labels import DocItemLabel
from docling.datamodel.settings import settings as docling_settings


from enterprise_compliance_assistant.ingestion.schemas import (
    DocumentBlock,
    ParsedDocument,
)

# Drop boilerplate layout elements that polute BM25 term frequencies and split sentences across pages
_SKIP_LABELS = {
    DocItemLabel.PAGE_HEADER,
    DocItemLabel.PAGE_FOOTER,
    DocItemLabel.FOOTNOTE,
    DocItemLabel.PICTURE,
}

# Guardrail threshold: born-digital compliance PDFs average far more than 50 chars/page.
# Anything below this indicates a scanned image-only PDF or a corrupted/empty file.
_MIN_CHARS_PER_PAGE = 50

# Ordered from most specific dotted depth to broad top-level containers
_RE_CONTAINER = re.compile(
    r"^(chapter|part|annex(?:ure)?|appendix|schedule)\b",
    re.IGNORECASE,
)
_RE_LEVEL_4 = re.compile(r"^\d+\.\d+\.\d+\.?\s+")       # e.g., "4.2.1 Sub-clause"
_RE_LEVEL_3 = re.compile(r"^\d+\.\d+\.?\s+")            # e.g., "4.2 Risk Management"
_RE_LEVEL_2 = re.compile(
    r"^(?:(?:section|clause|article|para(?:graph)?)\s+\d+|\d+\.)\s+",
    re.IGNORECASE,
)                                                       # e.g., "4. Governance" or "Section 4"


def _infer_heading_level(
    text: str,
    docling_level: int,
    heading_stack: list[tuple[int, str]],
) -> int:
    """Infer semantic heading depth from legal/regulatory numbering.

    Overrides Docling's flat level=1 so sections nest inside Chapters/Annexes.
    """
    clean = text.strip()

    if _RE_CONTAINER.match(clean):
        return 1
    if _RE_LEVEL_4.match(clean):
        return 4
    if _RE_LEVEL_3.match(clean):
        return 3
    if _RE_LEVEL_2.match(clean):
        return 2

    # Unnumbered heading fallback: if we are already inside a Level-1 container
    # (like "CHAPTER II"), nest unnumbered subheadings at Level 2 instead of
    # wiping out the Chapter.
    if docling_level == 1 and heading_stack and heading_stack[0][0] == 1:
        if _RE_CONTAINER.match(heading_stack[0][1]):
            return 2

    return docling_level


class EmptyOrScannedPDFError(ValueError):
    """Raised when a PDF yields too little text to be a born-digital document."""


class DoclingPDFParser:
    """Structure-aware PDF parser using Docline (CPU-only, OCR disabled).

    Note: Instantiate this class ONCE per application startup (e.g. app.state.pdf_parser),
    not per request-Docling loads layout and TableFormer ML weights into memory on init.
    """

    def __init__(self, num_threads: int = 4, cache_dir: str = "data/parsed") -> None:

        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._num_threads = num_threads

        # Lazy-loaded so cache hits never load Docling weights or allocate VRAM
        self._converter: DocumentConverter | None = None

    def _get_converter(self) -> DocumentConverter:
        if self._converter is None:
            # Default page_batch_size is 4; drop to 1 to prevent CUDA OOM on 2 GB VRAM
            docling_settings.perf.page_batch_size = 1

            pipeline_options = PdfPipelineOptions(
                do_ocr=False,  # All corpus PDFs are born-digital; disabling OCR cuts parsing latency and RAM significantly,
                do_table_structure=True,  # Enabling ML-based table structure detection (handles both bordered and borderless tables),
                table_structure_options=TableStructureOptions(
                    mode=TableFormerMode.FAST  # FAST mode gives strong Markdown table accuracy without the heavy CPU cost of ACCURATE
                ),
                accelerator_options=AcceleratorOptions(
                    num_threads=self._num_threads,
                    device=AcceleratorDevice.CUDA,  # Pin layout inference to CUDA
                ),
            )

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
        return self._converter

    def parse(
        self, pdf_path: str | Path, force_reparse: bool = False
    ) -> ParsedDocument:
        """Parse a PDF into ordered, section-aware DocumentBlocks.

        Note: This method is synchronus and CPU-bound. Call it via async library.
        """

        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        # Hash raw bytes before parsing so ingest can detect exact re-uploads
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        # 1. Check checkpoint first (before initializing Docling)
        cache_path: Path | None = None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = (
                self._cache_dir / f"{path.stem}_{file_hash[:12]}_{PARSER_VERSION}.json"
            )
            if cache_path.is_file() and not force_reparse:
                return ParsedDocument.model_validate_json(
                    cache_path.read_text(encoding="utf-8")
                )

        # 2. Cache miss -> run Docling
        try:
            # Run Docling layout + analysis + table extraction
            result = self._get_converter().convert(path)
            doc = result.document

            page_count = max(len(doc.pages), 1)
            blocks: list[DocumentBlock] = []

            # Stack of (heading-level, heading text) tuples to maintain nested section breadcrumbs
            heading_stack: list[tuple[int, str]] = []
            total_chars = 0

            # Walk the structured document tree in reading order rather than calling export_to_markdown().
            # because export_to_markdown() flattens the document and discards per-element-page numbers

            for item, _depth in doc.iterate_items():
                # Skip running headers, footers, footnotes, and images
                label = getattr(item, "label", None)
                if label in _SKIP_LABELS:
                    continue

                # Extract the 1-indexed page number from Docling's provenance metadata (fallback to 1)
                page_num = item.prov[0].page_no if getattr(item, "prov", None) else 1

                # --- Case 1: Section Heading ---
                if isinstance(item, SectionHeaderItem):
                    text = item.text.strip()
                    if not text:
                        continue

                    # Pop any headings at the same or deeper level before pushing the new heading.
                    # Example: stack [(1, "4. Security"), (2, "4.1 Access")] + new (2, "4.2 Breach")
                    # becomes [(1, "4. Security"), (2, "4.2 Breach")].

                    docling_level = getattr(item, "level", 1) or 1
                    level = _infer_heading_level(text, docling_level, heading_stack)
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, text))

                    section_path = " > ".join(h for _, h in heading_stack)
                    blocks.append(
                        DocumentBlock(
                            block_index=len(blocks),
                            block_type="heading",
                            text=text,
                            section_path=section_path,
                            page_num=page_num,
                        )
                    )

                    total_chars += len(text)

                # --- Case 2: Tables ---
                elif isinstance(item, TableItem):
                    # Convert structured table cells into a single Markdown table block so Stage 2
                    # never accidentally splits a table mid-row or detaches values from column headers.
                    md_table = item.export_to_markdown(doc=doc).strip()
                    if not md_table:
                        continue

                    section_path = (
                        " > ".join(h for _, h in heading_stack) or "Document Root"
                    )

                    blocks.append(
                        DocumentBlock(
                            block_index=len(blocks),
                            block_type="table",
                            text=md_table,
                            section_path=section_path,
                            page_num=page_num,
                        )
                    )

                    total_chars += len(md_table)

                # --- Case 3: Body Paragraphs & Bullets
                elif isinstance(item, (ListItem, TextItem)):
                    text = item.text.strip()
                    if not text:
                        continue

                    section_path = (
                        " > ".join(h for _, h in heading_stack) or "Document Root"
                    )

                    block_type = (
                        "list_item" if isinstance(item, ListItem) else "paragraph"
                    )
                    blocks.append(
                        DocumentBlock(
                            block_index=len(blocks),
                            block_type=block_type,
                            text=text,
                            section_path=section_path,
                            page_num=page_num,
                        )
                    )
                    total_chars += len(text)

            # Fail fast if the PDF yielded no usable text (prevents silently storing 0 chunks)
            if not blocks or (total_chars / page_count) < _MIN_CHARS_PER_PAGE:
                raise EmptyOrScannedPDFError(
                    f"{path.name}: extracted {total_chars} chars across {page_count} page(s). "
                    "PDF may be scanned or empty."
                )

            parsed_doc = ParsedDocument(
                source_path=str(path),
                sha256=file_hash,
                page_count=page_count,
                blocks=blocks,
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 3. Write checkpoint atomically (temp file -> rename prevents half-written JSON on crash)
        if cache_path is not None:
            tmp_path = cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(parsed_doc.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(cache_path)

        return parsed_doc
