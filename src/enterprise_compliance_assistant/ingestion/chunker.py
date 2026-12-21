"""Structure-aware Parent-Child Chunker.

Consumes a parser-agnostic ParsedDocument + DocumentMetadata and produces:
  - ParentChunks (~1,200 tokens, clean text) for LLM reading & citation checks.
  - ChildChunks (~350 tokens, metadata-prefixed) for BM25 + vector hybrid search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import tiktoken

from enterprise_compliance_assistant.ingestion.schemas import (
    ChildChunk,
    ChunkingResult,
    DocumentBlock,
    DocumentMetadata,
    ParentChunk,
    ParsedDocument,
)
from enterprise_compliance_assistant.core.config import ChunkingSettings


@dataclass
class _SectionGroup:
    """Internal working container for a contiguous run of blocks in one section."""

    section_path: str
    blocks: list[DocumentBlock] = field(default_factory=list)

    @property
    def segments(self) -> list[str]:
        """Breadcrumb split into individiual heading levels."""
        return [part.strip() for part in self.section_path.split(" > ") if part.strip()]

    @property
    def parent_segments(self) -> list[str]:
        """All headings levels above the leaf (empty for top-level chapters)"""
        return self.segments[:-1]


class ParentChildChunker:
    """Builds 1-to-N ParentChunk -> ChildChunk hierarchies from a ParsedDocument"""

    def __init__(self, config: ChunkingSettings) -> None:
        self.config = config
        self._enc = tiktoken.get_encoding(self.config.ENCODING_NAME)

    # ------------------------------------------------------------------
    # Token helpers
    # ------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Count tokens safely without crashing on literal special-token strings"""
        # disallowed_special=() prevents ValueError if a PDF contains text like '<|endoftext|>'
        return len(self._enc.encode(text, disallowed_special=()))

    def _encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def _decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def chunk(
        self, parsed_doc: ParsedDocument, metadata: DocumentMetadata
    ) -> ChunkingResult:
        """Run the full 4-step chunking pipeline on a ParsedDocument"""

        if not parsed_doc.blocks:
            return ChunkingResult()

        # Step 1: Group blocks by section_path and fold orphan headings forward
        sections = self._group_blocks_into_sections(parsed_doc.blocks)

        # Step 2: Merge tiny siblings sections (<150 tokens) under the same top-level heading.
        merged_sections = self._merge_tiny_sibling_sections(sections)

        # Step 3: Build ParentChunks (splitting oversized sections safely on block/row boundaries)
        parent_pairs = self._build_parents(merged_sections, metadata.doc_id)

        # Step 4: Slice each parent's blocks into prefixed ChildChunks
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        global_child_idx = 0

        for parent, parent_blocks in parent_pairs:
            parents.append(parent)
            parent_children, global_child_idx = self._build_children_for_parent(
                parent=parent,
                blocks=parent_blocks,
                metadata=metadata,
                start_chunk_index=global_child_idx,
            )
            children.extend(parent_children)

        return ChunkingResult(parents=parents, children=children)

    # ------------------------------------------------------------------
    # Step 1: Section grouping + orphan heading protection
    # ------------------------------------------------------------------
    def _group_blocks_into_sections(
        self, blocks: list[DocumentBlock]
    ) -> list[_SectionGroup]:
        """Group consecutive blocks by section_path without leaving heading-only sections."""

        groups: list[_SectionGroup] = []
        pending_headings: list[DocumentBlock] = []

        for block in blocks:
            text = block.text.strip()
            if not text:
                continue

            # Buffer headings so a title never becomes a standalone parent chunk
            if block.block_type == "heading":
                pending_headings.append(block)
                continue

            section_path = block.section_path or "Document Root"

            # Start a new section group if section_path changed (or this is the first group)
            if not groups or groups[-1].section_path != section_path:
                groups.append(
                    _SectionGroup(
                        section_path=section_path, blocks=[*pending_headings, block]
                    )
                )
            else:
                groups[-1].blocks.extend(pending_headings)
                groups[-1].blocks.append(block)

            pending_headings.clear()

        # Edge case: trailing headings at EOF with no body text after them
        if pending_headings and groups:
            groups[-1].blocks.extend(pending_headings)

        return groups

    def _blocks_token_count(self, blocks: list[DocumentBlock]) -> int:
        return self.count_tokens(self._join_blocks(blocks))

    @staticmethod
    def _join_blocks(blocks: list[DocumentBlock]) -> str:
        return "\n\n".join(b.text.strip() for b in blocks if b.text.strip())

    @staticmethod
    def _common_prefix(a: list[str], b: list[str]) -> list[str]:
        """Return the longest shared leading heading path between two breadcrumbs"""
        prefix: list[str] = []
        for seg_a, seg_b in zip(a, b):
            if seg_a != seg_b:
                break
            prefix.append(seg_a)
        return prefix

    def _merge_tiny_sibling_sections(
        self, sections: list[_SectionGroup]
    ) -> list[_SectionGroup]:
        """Merge consecutive tiny sections (<150 tokens) only when they are true
        siblings (same immediate parent) or a parent intro followed by its own subsection,
        preserving their deepest common breadcrumb
        """
        if not sections:
            return []

        merged: list[_SectionGroup] = [sections[0]]

        for nxt in sections[1:]:
            prev = merged[-1]
            prev_tokens = self._blocks_token_count(prev.blocks)
            nxt_tokens = self._blocks_token_count(nxt.blocks)

            # Case 1: True siblings sharing the same non-empty immediate parent
            # e.g. "Ch I > B > 1" and "Ch I > B  > 2"
            are_siblings = (
                bool(prev.parent_segments)
                and prev.parent_segments == nxt.parent_segments
            )

            # Case 2: Short parent into followed by directly by its own subsection
            # e.g. "Ch I > B" followed by "Ch I > B > 1"
            is_parent_to_child = (
                len(nxt.segments) > len(prev.segments)
                and nxt.segments[: len(prev.segments)] == prev.segments
            )

            has_tiny_side = (
                prev_tokens < self.config.SMALL_SECTION_MERGE_THRESHOLD
                or nxt_tokens < self.config.SMALL_SECTION_MERGE_THRESHOLD
            )

            fits_in_parent = (prev_tokens + nxt_tokens) <= self.config.PARENT_MAX_TOKENS

            if (
                (are_siblings or is_parent_to_child)
                and has_tiny_side
                and fits_in_parent
            ):
                prev.blocks.extend(nxt.blocks)
                # Keep the deepest common path (e.g. "Ch I > B"), never collapsing to root
                common = self._common_prefix(prev.segments, nxt.segments)
                prev.section_path = " > ".join(common)
            else:
                merged.append(nxt)

        return merged

    # ------------------------------------------------------------------
    # Step 3: Build ParentChunks (~1,200 tokens, clean text)
    # ------------------------------------------------------------------
    def _build_parents(
        self, sections: list[_SectionGroup], doc_id: str
    ) -> list[tuple[ParentChunk, list[DocumentBlock]]]:
        """Park each section into one or more ParentChunks <= parent_max_tokens.

        Returns (ParentChunk, blocks) pairs so Step 4 still knows which blocks are tables vs. prose
        without re-parsing Markdown."""

        results: list[tuple[ParentChunk, list[DocumentBlock]]] = []
        parent_counter = 0

        for section in sections:
            # First expand any single block that itself exceeds parent_max_tokens
            normalized_blocks: list[DocumentBlock] = []
            for block in section.blocks:
                if self.count_tokens(block.text) <= self.config.PARENT_MAX_TOKENS:
                    normalized_blocks.append(block)
                elif block.block_type == "table":
                    # Repeat the 2 Markdown header lines on every split piece of a giant table
                    for table_part in self._split_markdown_table(
                        block.text, self.config.PARENT_MAX_TOKENS, self.config.PARENT_MAX_TOKENS
                    ):
                        normalized_blocks.append(
                            block.model_copy(update={"text": table_part})
                        )
                else:
                    # Rare case: a single prose block > 1200 tokens
                    for text_part in self._split_text_by_tokens(
                        block.text,
                        max_tokens=self.config.PARENT_MAX_TOKENS,
                        overlap_tokens=0,
                    ):
                        normalized_blocks.append(
                            block.model_copy(update={"text": text_part})
                        )

            # Pack normalized blocks greedily up to parent_max_tokens
            current_blocks: list[DocumentBlock] = []
            current_tokens = 0

            for block in normalized_blocks:
                block_tokens = self.count_tokens(block.text)

                if (
                    current_blocks
                    and (current_tokens + block_tokens) > self.config.PARENT_MAX_TOKENS
                ):
                    parent_counter += 1
                    results.append(
                        self._finalize_parent(
                            doc_id=doc_id,
                            parent_index=parent_counter,
                            section_title=section.section_path,
                            blocks=current_blocks,
                        )
                    )
                    current_blocks = [block]
                    current_tokens = block_tokens
                else:
                    current_blocks.append(block)
                    current_tokens += block_tokens

            if current_blocks:
                parent_counter += 1
                results.append(
                    self._finalize_parent(
                        doc_id=doc_id,
                        parent_index=parent_counter,
                        section_title=section.section_path,
                        blocks=current_blocks,
                    )
                )
        return results

    def _finalize_parent(
        self,
        doc_id: str,
        parent_index: int,
        section_title: str,
        blocks: list[DocumentBlock],
    ) -> tuple[ParentChunk, list[DocumentBlock]]:
        content = self._join_blocks(blocks)
        pages = [b.page_num for b in blocks]
        parent = ParentChunk(
            parent_id=f"{doc_id}_p{parent_index:04d}",
            doc_id=doc_id,
            section_title=section_title,
            page_start=min(pages),
            page_end=max(pages),
            content=content,
            token_count=self.count_tokens(content),
        )
        return parent, blocks

    # ------------------------------------------------------------------
    # Step 4: Slice Parent -> ChildChunks (~350 tokens, prefixed)
    # ------------------------------------------------------------------

    def _build_children_for_parent(
        self,
        parent: ParentChunk,
        blocks: list[DocumentBlock],
        metadata: DocumentMetadata,
        start_chunk_index: int,
    ) -> tuple[list[ChildChunk], int]:
        """Slice one parent's blocks into prefixed ChildChunks.

        Key invariants:
          1. Prefix token count is subtracted from the 350-token budget first.
          2. Prose children carry ~50 tokens of overlap within the same parent.
          3. Tables NEVER overlap with prose and NEVER split mid-row."""

        # Reserve prefix tokens using the parent's full page range as worst-case width
        sample_prefix = self._build_prefix(
            metadata=metadata,
            section_title=parent.section_title,
            page_start=parent.page_start,
            page_end=parent.page_end,
        )

        prefix_tokens = self.count_tokens(sample_prefix + "\n")
        body_budget = max(50, self.config.CHILD_MAX_TOKENS - prefix_tokens)

        children: list[ChildChunk] = []
        local_idx = 0
        global_idx = start_chunk_index

        prose_buffer: list[DocumentBlock] = []
        prev_prose_tail_tokens: list[int] = (
            []
        )  # Overlap carried only across prose children

        def emit_child(body_text: str, page_start: int, page_end: int) -> None:
            nonlocal local_idx, global_idx
            local_idx += 1
            prefix = self._build_prefix(
                metadata=metadata,
                section_title=parent.section_title,
                page_start=page_start,
                page_end=page_end,
            )
            full_text = f"{prefix}\n{body_text}"
            children.append(
                ChildChunk(
                    child_id=f"{parent.parent_id}_c{local_idx:04d}",
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    chunk_index=global_idx,
                    section_title=parent.section_title,
                    page_num=page_start,
                    content=full_text,
                    token_count=self.count_tokens(full_text),
                )
            )

            global_idx += 1

        def flush_prose_buffer() -> None:
            """Pack buffered prose blocks into one or more overlapping children."""
            nonlocal prose_buffer, prev_prose_tail_tokens
            if not prose_buffer:
                return

            # Walk buffered prose blocks, emitting children whenever we hit body budget
            chunk_texts: list[str] = []
            chunk_pages: list[int] = []
            chunk_tokens = 0

            # Seed with overlap from the previous prose child in this parent (if any)
            if prev_prose_tail_tokens:
                overlap_str = self._decode(prev_prose_tail_tokens).strip()
                if overlap_str:
                    chunk_texts.append(overlap_str)
                    chunk_tokens += len(prev_prose_tail_tokens)

            for blk in prose_buffer:
                blk_tokens = self.count_tokens(blk.text)

                # If a single prose block is larger than body budget, flush current
                # buffer first, then slice the oversized block with token overlap.

                if blk_tokens > body_budget:
                    if chunk_texts:
                        body = "\n\n".join(chunk_texts)
                        p_start = min(chunk_pages) if chunk_pages else blk.page_num
                        p_end = max(chunk_pages) if chunk_pages else blk.page_num
                        emit_child(body, p_start, p_end)
                        chunk_texts, chunk_pages, chunk_tokens = [], [], 0

                    pieces = self._split_text_by_tokens(
                        blk.text,
                        max_tokens=body_budget,
                        overlap_tokens=self.config.CHILD_OVERLAP_TOKENS,
                    )
                    for piece in pieces:
                        emit_child(piece, blk.page_num, blk.page_num)

                    # Save tail of last piece for overlap into any subsequent prose block
                    last_tokens = self._encode(pieces[-1])
                    prev_prose_tail_tokens = last_tokens[
                        -self.config.CHILD_OVERLAP_TOKENS :
                    ]
                    continue

                # Normal case: check if adding this block overflows body_budget
                if chunk_texts and (chunk_tokens + blk_tokens) > body_budget:
                    body = "\n\n".join(chunk_texts)
                    p_start = min(chunk_pages) if chunk_pages else blk.page_num
                    p_end = max(chunk_pages) if chunk_pages else blk.page_num
                    emit_child(body, p_start, p_end)

                    # Carry ~50 trailing tokens into the next prose child
                    body_toks = self._encode(body)
                    prev_prose_tail_tokens = body_toks[
                        -self.config.CHILD_OVERLAP_TOKENS :
                    ]
                    overlap_str = self._decode(prev_prose_tail_tokens).strip()

                    chunk_texts = [overlap_str, blk.text] if overlap_str else [blk.text]
                    chunk_pages = [blk.page_num]
                    chunk_tokens = self.count_tokens("\n\n".join(chunk_texts))
                else:
                    chunk_texts.append(blk.text)
                    chunk_pages.append(blk.page_num)
                    chunk_tokens += blk_tokens

            # Emit any remaining prose in the buffer
            if chunk_texts:
                body = "\n\n".join(chunk_texts)
                p_start = min(chunk_pages) if chunk_pages else prose_buffer[-1].page_num
                p_end = max(chunk_pages) if chunk_pages else prose_buffer[-1].page_num
                emit_child(body, p_start, p_end)
                body_toks = self._encode(body)
                prev_prose_tail_tokens = body_toks[-self.config.CHILD_OVERLAP_TOKENS :]

            prose_buffer = []

        # Iterate over parent's blocks, keeping tables isolated from prose overlap
        for block in blocks:
            if block.block_type == "table":
                flush_prose_buffer()
                # Reset overlap so prose never bleeds into a table or across a table
                prev_prose_tail_tokens = []

                table_parts = self._split_markdown_table(
                    table_md=block.text,
                    max_tokens=body_budget,
                    single_row_hard_max=self.config.TABLE_ROW_HARD_MAX_TOKENS,
                )
                for part in table_parts:
                    emit_child(part, block.page_num, block.page_num)
            else:
                prose_buffer.append(block)

        flush_prose_buffer()
        return children, global_idx

    # ------------------------------------------------------------------
    # Table-aware splitting & text helpers
    # ------------------------------------------------------------------

    def _split_markdown_table(
        self, table_md: str, max_tokens: int, single_row_hard_max: int | None = 750
    ) -> list[str]:
        """Split a Github-Flavoured Markdown table strictly on row boundaries,
        repeating the 2 header lines (`| col |` and `|---|`) on every chunk."""

        if self.count_tokens(table_md) <= max_tokens:
            return [table_md]

        lines = [line for line in table_md.strip().splitlines() if line.strip()]

        # Need at least header + separator + 1 data row to treat as a standard GFM table
        if len(lines) < 3 or not lines[1].lstrip().startswith("|"):
            return self._split_text_by_tokens(table_md, max_tokens, overlap_tokens=0)

        header_block = f"{lines[0]}\n{lines[1]}"
        header_tokens = self.count_tokens(header_block)
        data_rows = lines[2:]
        hard_cap = single_row_hard_max or max_tokens

        chunks: list[str] = []
        current_rows: list[str] = []
        current_tokens = header_tokens

        for row in data_rows:
            row_tokens = self.count_tokens("\n" + row)

            # Edge case: a single row + headers exceed max_tokens
            if (header_tokens + row_tokens) > max_tokens:
                # Flush any accumulated normal rows first
                if current_rows:
                    chunks.append(header_block + "\n" + "\n".join(current_rows))
                    current_rows = []
                    current_tokens = header_tokens

                # Allow soft-overflow up to hard cap (750 tokens) to keep row intact
                if (header_tokens + row_tokens) <= hard_cap:
                    chunks.append(f"{header_block}\n{row}")
                else:
                    # Extreme fallback: row exceeds 750 tokens, sub split row text
                    row_budget = max(50, hard_cap - header_tokens)
                    for sub_row in self._split_text_by_tokens(
                        row, max_tokens=row_budget, overlap_tokens=0
                    ):
                        chunks.append(f"{header_block}\n{sub_row}")
                continue

            # Normal row: flush current table chunk if adding this row would overflow
            if current_rows and (current_tokens + row_tokens) > max_tokens:
                chunks.append(header_block + "\n" + "\n".join(current_rows))
                current_rows = [row]
                current_tokens = header_tokens + row_tokens
            else:
                current_rows.append(row)
                current_tokens += row_tokens
        if current_rows:
            chunks.append(header_block + "\n" + "\n".join(current_rows))

        return chunks

    def _split_text_by_tokens(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[str]:
        """Fallback sliding-window token splitter for single oversized blocks."""
        tokens = self._encode(text)
        if len(tokens) <= max_tokens:
            return [text]

        # Ensure step is always >= 1 to prevent infinite loops
        step = max(1, max_tokens - overlap_tokens)
        pieces: list[str] = []

        for start in range(0, len(tokens), step):
            end = start + max_tokens
            piece = self._decode(tokens[start:end]).strip()
            if piece:
                pieces.append(piece)
            if end >= len(tokens):
                break
        return pieces

    def _build_prefix(
        self,
        metadata: DocumentMetadata,
        section_title: str,
        page_start: int,
        page_end: int,
    ) -> str:
        """Build the compact contextual prefix prepended to ChildChunk.content."""
        pages = (
            f"p.{page_start}"
            if page_start == page_end
            else f"p.{page_start}-{page_end}"
        )
        return (
            f"[{metadata.title} | {metadata.vendor_name} | "
            f"{metadata.doc_type} | {section_title} | {pages}]"
        )
