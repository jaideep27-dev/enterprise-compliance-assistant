from datetime import date

import pytest

from enterprise_compliance_assistant.ingestion.chunker import ParentChildChunker
from enterprise_compliance_assistant.core.config import chunking_settings
from enterprise_compliance_assistant.ingestion.schemas import (
    ChunkingResult,
    DocumentBlock,
    DocumentMetadata,
    ParsedDocument,
)


# Function-scoped fixtures (the default) create a fresh instance per test,
# preventing accidental state mutation from leaking across test cases.
@pytest.fixture
def metadata() -> DocumentMetadata:
    return DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )


@pytest.fixture
def chunker() -> ParentChildChunker:
    return ParentChildChunker(config=chunking_settings)


def test_empty_and_orphan_heading_protection(
    chunker: ParentChildChunker, metadata: DocumentMetadata
):
    parsed_doc = ParsedDocument(
        source_path="data/raw/cloudhost_msa_2024.pdf",
        sha256="a" * 64,
        page_count=2,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="4. Data Security",
                section_path="4. Data Security",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="heading",
                text="4.1 Encryption Standards",
                section_path="4. Data Security > 4.1 Encryption Standards",
                page_num=1,
            ),
            DocumentBlock(
                block_index=2,
                block_type="paragraph",
                text="   \n  ",
                section_path="4. Data Security > 4.1 Encryption Standards",
                page_num=1,
            ),
            DocumentBlock(
                block_index=3,
                block_type="paragraph",
                text=(
                    "CloudHost shall encrypt all ApexPay customer data at rest "
                    "using AES-256 and in transit using TLS 1.3."
                ),
                section_path="4. Data Security > 4.1 Encryption Standards",
                page_num=1,
            ),
            DocumentBlock(
                block_index=4,
                block_type="heading",
                text="5. Trailing Orphan Section",
                section_path="5. Trailing Orphan Section",
                page_num=2,
            ),
        ],
    )

    chunking_result: ChunkingResult = chunker.chunk(
        parsed_doc=parsed_doc, metadata=metadata
    )

    parents = chunking_result.parents
    children = chunking_result.children

    # Exactly 1 parent and 1 child: orphan headings (Blocks 0, 4) and
    # whitespace-only text (Block 2) must not emit empty or duplicate chunks.
    assert len(parents) == 1
    assert len(children) == 1

    parent = parents[0]
    child = children[0]

    # Parent invariants: clean body preserved, trailing orphan dropped, within ceiling.
    assert parent.content.strip() != ""  # Guard against whitespace-only parent chunks
    assert "AES-256" in parent.content  # Real body text survived orphan buffering

    assert (
        0 < parent.token_count <= chunking_settings.PARENT_MAX_TOKENS
    )  # Positive count within LLM context cap

    # Child invariants: searchable body preserved, trailing orphan dropped, within ceiling.
    assert child.content.strip() != ""  # Guard against empty vectors/BM25 entries
    assert "AES-256" in child.content

    assert 0 < child.token_count <= chunking_settings.CHILD_MAX_TOKENS

    # Relational & ordering invariants required by ParadeDB foreign keys and citation sorting.
    assert (
        parent.doc_id == metadata.doc_id
    )  # Both tiers trace back to the same source document
    assert child.doc_id == metadata.doc_id
    assert (
        parent.parent_id == child.parent_id
    )  # Child links to its parent for retrieval-time parent join
    assert (
        child.chunk_index == 0
    )  # First (and only) child starts 0-based sequential document indexing

    # Breadcrumb & page-range invariants: orphan heading on page 2 must not pollute page bounds.
    assert (
        parent.section_title == "4. Data Security > 4.1 Encryption Standards"
    )  # Full heading stack preserved
    assert child.section_title == "4. Data Security > 4.1 Encryption Standards"

    # Prefix separation invariant: metadata prefix boosts child search (BM25 + dense),
    # while parent stays unprefixed so post-generation citation verification stays clean.
    # (Adjust prefix string if your formatter emits "[Doc: CloudHost..." instead.)
    assert "[CloudHost Master Services Agreement" in child.content
    assert "[CloudHost Master Services Agreement" not in parent.content


def test_tiny_section_merging(chunker: ParentChildChunker, metadata: DocumentMetadata):
    # 1.1 and 1.2 are <150-token siblings under "1. General Terms" (pages 1-2);
    # 2.1 is also <150 tokens but lives under a separate top-level branch.
    tiny_sections_doc = ParsedDocument(
        source_path="data/raw/cloudhost_msa_2024.pdf",
        sha256="b" * 64,
        page_count=2,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Definitions",
                section_path="1. General Terms > 1.1 Definitions",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "Confidential Information means any non-public technical, "
                    "business, or customer data disclosed by ApexPay to CloudHost "
                    "under this Agreement, whether in written or electronic form."
                ),
                section_path="1. General Terms > 1.1 Definitions",
                page_num=1,
            ),
            DocumentBlock(
                block_index=2,
                block_type="heading",
                text="1.2 Scope of Services",
                section_path="1. General Terms > 1.2 Scope of Services",
                page_num=2,
            ),
            DocumentBlock(
                block_index=3,
                block_type="paragraph",
                text=(
                    "CloudHost shall provide managed cloud hosting, automated "
                    "daily backups, and 24x7 infrastructure monitoring for "
                    "ApexPay's production payment workloads."
                ),
                section_path="1. General Terms > 1.2 Scope of Services",
                page_num=2,
            ),
            DocumentBlock(
                block_index=4,
                block_type="heading",
                text="2.1 Payment Schedule",
                section_path="2. Commercial Terms > 2.1 Payment Schedule",
                page_num=2,
            ),
            DocumentBlock(
                block_index=5,
                block_type="paragraph",
                text=(
                    "ApexPay shall pay undisputed invoices within thirty (30) "
                    "calendar days of receipt via NEFT or RTGS transfer."
                ),
                section_path="2. Commercial Terms > 2.1 Payment Schedule",
                page_num=2,
            ),
        ],
    )

    chunking_result = chunker.chunk(
        parsed_doc=tiny_sections_doc,
        metadata=metadata,
    )

    parents = chunking_result.parents
    children = chunking_result.children

    assert len(parents) == 2
    assert len(children) == 2

    # Parent 0: merged siblings should roll up to their deepest common parent and span pages 1-2
    parent_one = parents[0]
    children_one = [c for c in children if c.parent_id == parent_one.parent_id]
    assert len(children_one) == 1

    assert parent_one.section_title == "1. General Terms"
    assert parent_one.page_start == 1 and parent_one.page_end == 2
    assert (
        "24x7 infrastructure monitoring" in parent_one.content
        and "Confidential Information" in parent_one.content
    )
    assert "via NEFT or RTGS" not in parent_one.content

    for child in children_one:
        assert child.section_title == "1. General Terms"
        assert 0 < child.token_count <= chunking_settings.CHILD_MAX_TOKENS

    # Parent 1: different branch must stay isolated with its full section path intact
    parent_two = parents[1]
    children_two = [c for c in children if c.parent_id == parent_two.parent_id]
    assert len(children_two) == 1

    assert parent_two.section_title == "2. Commercial Terms > 2.1 Payment Schedule"
    assert parent_two.page_start == 2 and parent_two.page_end == 2
    assert (
        "24x7 infrastructure monitoring" not in parent_two.content
        and "Confidential Information" not in parent_two.content
    )
    assert "via NEFT or RTGS" in parent_two.content

    for child in children_two:
        assert child.section_title == "2. Commercial Terms > 2.1 Payment Schedule"
        assert 0 < child.token_count <= chunking_settings.CHILD_MAX_TOKENS

    # Child indices must remain globally sequential across parents
    assert [c.chunk_index for c in children] == [0, 1]


def test_mixed_prose_plus_soft_overflow_table(
    chunker: ParentChildChunker, metadata: DocumentMetadata
):
    table_rows = [
        "| Tier | Monthly Uptime Band | Credit Percentage | Notification Window | Remediation Requirement |",
        "| --- | --- | --- | --- | --- |",
        *[
            (
                f"| Tier {i:02d} | {99.95 - i * 0.05:.2f}% to {99.99 - i * 0.05:.2f}% | "
                f"{i * 2}% of monthly fee | Within 24 hours | "
                f"Written root cause analysis delivered to ApexPay CISO for incident band {i:02d} |"
            )
            for i in range(1, 16)
        ],
    ]


    mixed_table_doc = ParsedDocument(
        source_path="data/raw/cloudhost_msa_2024.pdf",
        sha256="c" * 64,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="6.1 Service Level Credits",
                section_path="6. Service Levels > 6.1 Service Level Credits",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost guarantees continuous production availability for "
                    "ApexPay payment gateways. If monthly availability falls below "
                    "the committed threshold, tiered monthly uptime credits apply "
                    "strictly per the schedule below:"
                ),
                section_path="6. Service Levels > 6.1 Service Level Credits",
                page_num=1,
            ),
            DocumentBlock(
                block_index=2,
                block_type="table",
                text="\n".join(table_rows),
                section_path="6. Service Levels > 6.1 Service Level Credits",
                page_num=1,
            ),
            DocumentBlock(
                block_index=3,
                block_type="paragraph",
                text=(
                    "Credit disputes must be submitted in writing within thirty (30) "
                    "calendar days of invoice issuance. Undisputed credits shall be "
                    "applied automatically to the immediately following billing cycle."
                ),
                section_path="6. Service Levels > 6.1 Service Level Credits",
                page_num=1,
            ),
        ],
    )

    chunking_results = chunker.chunk(
        parsed_doc=mixed_table_doc,
        metadata=metadata
    )

    parents = chunking_results.parents
    children = chunking_results.children

    # Checking chunks count
    assert len(parents) == 1
    assert len(children) == 5

    parent_one = parents[0]

    # All the text should be included in parent (tables, paragraph).
    assert "Credit disputes" in parent_one.content
    assert "CloudHost guarantees" in parent_one.content
    assert "| Tier | Monthly Uptime Band |" in parent_one.content

    child_one = children[0]
    # Child one only contain paragraph and not table.
    assert "---" not in child_one.content
    assert "Credit disputes" not in child_one.content
    assert "CloudHost guarantees" in child_one.content

    # Child 1 - 3 are table chunks because of table size.
    child_table = children[1:4]
    for child in child_table:
        assert "| Tier | Monthly Uptime Band | Credit Percentage | Notification Window | Remediation Requirement |" in child.content
        assert "| --- | --- | --- | --- | --- |" in child.content
        assert 0 < child.token_count <= chunking_settings.TABLE_ROW_HARD_MAX_TOKENS
        # Prose should not be included in the chunks.
        assert "schedule below:" not in child.content
        assert "Credit disputes" not in child.content

    child_last = children[4]
    # Child 4 is paragraph chunk
    assert "---" not in child_last.content
    assert "Credit disputes" in child_last.content
    assert "CloudHost guarantees" not in child_last.content
    assert "Tier 15" not in child_last.content

    assert [c.chunk_index for c in children] == [0, 1, 2, 3, 4]


def test_single_oversized_table_row_soft_overflow(
    chunker: ParentChildChunker,
    metadata: DocumentMetadata
):
    long_cell_clause = " ".join(
        f"Requirement {i:02d}: CloudHost must retain immutable audit logs in Mumbai region "
        f"with AES-256 encryption, RBAC access controls, and quarterly penetration testing "
        f"verified by an RBI-empanelled CERT-In auditor."
        for i in range(1, 16)
    )

    oversized_row_table = "\n".join([
        "| Control ID | Obligation Summary |",
        "| --- | --- |",
        "| CTRL-01 | Maintain 99.95% monthly availability for ApexPay production gateways. |",
        f"| CTRL-02 | {long_cell_clause} |",
        "| CTRL-03 | Notify ApexPay CISO within 24 hours of any confirmed security breach. |",
    ])

    oversized_row_doc = ParsedDocument(
        source_path="data/raw/cloudhost_msa_2024.pdf",
        sha256="d" * 64,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="7.1 Audit and Logging Controls",
                section_path="7. Compliance Controls > 7.1 Audit and Logging Controls",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="table",
                text=oversized_row_table,
                section_path="7. Compliance Controls > 7.1 Audit and Logging Controls",
                page_num=1,
            ),
        ],
    )

    chunking_result = chunker.chunk(
        parsed_doc=oversized_row_doc,
        metadata=metadata
    )

    parents = chunking_result.parents
    children = chunking_result.children

    # Checking len of parent and child chunks
    assert len(parents) == 1
    assert len(children) == 4

    # Heading chunk (no table part inside this chunk)
    child_one = children[0]
    assert "7.1 Audit and Logging Controls" in child_one.content 
    assert "| --- |" not in child_one.content

    # Table chunk should be divided into 3 because 2nd row is 650 chunks (less than 750 cap) so 1st row
    # is created as a seperate chunk.
    child_two = children[1]
    assert "CTRL-01" in child_two.content
    assert "CTRL-02" not in child_two.content

    child_three = children[2]
    assert "CTRL-02" in child_three.content
    assert child_three.content.count("CERT-In auditor.") == 15

    child_four = children[3]
    assert "CTRL-03" in child_four.content

    
    
        
            