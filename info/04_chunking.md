
# Stage 2: Structure-Aware Parent-Child Chunking Architecture

**Module:** `src/enterprise_compliance_assistant/ingestion/chunker.py`
**Schemas:** `src/enterprise_compliance_assistant/ingestion/schemas.py`
**Inputs:** `ParsedDocument` (Stage 1 JSON checkpoint) + `DocumentMetadata`
**Outputs:** `ChunkingResult` (`list[ParentChunk]`, `list[ChildChunk]`)

---

## 1. The Core Idea (In Simple Terms)

RAG systems face a built-in trade-off:

* **Small chunks (~350 tokens)** are great for **search** (BM25 + vector similarity). They stay focused on one specific fact, so the search score is sharp.
* **Large chunks (~1,200 tokens)** are great for **LLM reasoning**. Compliance answers need surrounding clauses, exceptions, and full tables—not isolated sentences.

**Parent-Child Chunking solves both at once:**

1. Think of a **Child Chunk** as an **index card**—small, labeled with document metadata, and optimized to get matched by search.
2. Think of a **Parent Chunk** as the **full page/section**—clean, unprefixed text that gets handed to the LLM once its child chunk wins search.

Every child stores a foreign key (`parent_id`) pointing to its exact parent in PostgreSQL. In Week 2, hybrid search (`pg_search` BM25 + `pgvector` HNSW) searches `child_chunks`, then immediately joins `parent_chunks` to give the LLM complete context.

---

## 2. Token Budgets & Configuration (`ChunkerConfig`)

All token counts use `tiktoken` (`cl100k_base`) for fast, deterministic local counting.

| Parameter                         | Value    | Purpose                                                                         |
| --------------------------------- | -------- | ------------------------------------------------------------------------------- |
| `parent_max_tokens`             | `1200` | Max size of a `ParentChunk` sent to the LLM                                   |
| `small_section_merge_threshold` | `150`  | Tiny sections under this size can merge with close siblings                     |
| `child_max_tokens`              | `350`  | Total target size of a `ChildChunk` (**including** its metadata prefix) |
| `child_overlap_tokens`          | `50`   | Token overlap carried between consecutive prose children inside the same parent |
| `table_row_hard_max_tokens`     | `750`  | Soft-overflow ceiling for a single oversized Markdown table row                 |

> **Hardware & Model Fit:** We embed with `qwen3-embedding:0.6b` (`Q8_0`, 1,024 dimensions, **32,768-token context length**). Because the model's context window is 32K (not 512), a 350-token child or a 750-token soft-overflow table row will never be silently truncated.

---

## 3. Step-by-Step Pipeline Walkthrough (With Examples)

`ParentChildChunker.chunk(parsed_doc, metadata)` runs in four sequential steps.

### Step 1: Group Blocks by Section & Protect Orphan Headings

Stage 1 (`DoclingPDFParser`) outputs a flat list of `DocumentBlock` objects (`heading`, `paragraph`, `list_item`, `table`), each tagged with a `section_path` breadcrumb and `page_num`.

A common naive-chunking bug is emitting a heading all by itself as a 5-token chunk. We prevent this by buffering every `heading` block in `pending_headings` and gluing it onto the very next content block.

**Example:**

```text
Input blocks:
  [0] heading    | "SECTION 4: DATA SECURITY"           | section_path: "Section 4"
  [1] heading    | "4.1 Breach Notification"            | section_path: "Section 4 > 4.1 Breach Notification"
  [2] paragraph  | "Vendor shall notify within 24h..."  | section_path: "Section 4 > 4.1 Breach Notification"

Result:
  One section group containing [0, 1, 2] together—never a standalone heading chunk.
```

---

### Step 2: Smart Merging of Tiny Sibling Sections (Deepest Common Parent)

Compliance PDFs often have short 2-sentence clauses. Keeping every 40-token clause isolated starves the LLM of context, **but** blindly merging sections by top-level chapter would mix unrelated topics and erase 2nd/3rd-level headings.

We merge two adjacent sections **only if all three conditions hold:**

1. At least one section is tiny (`< 150` tokens).
2. Their combined size still fits in one parent (`<= 1,200` tokens).
3. They are **true siblings** (same immediate parent) OR a **parent intro followed directly by its own subsection**.

When merged, `section_path` becomes their **longest common prefix**—never collapsing all the way to the root chapter.

**Example (Multi-Nested Regulatory Headings):**

| Section A                                       | Section B                                       | Merged?       | Resulting `section_title` | Why                                                                |
| ----------------------------------------------- | ----------------------------------------------- | ------------- | --------------------------- | ------------------------------------------------------------------ |
| `Ch I > B. Applicability > 1. Banks` (60 tok) | `Ch I > B. Applicability > 2. NBFCs` (70 tok) | **Yes** | `Ch I > B. Applicability` | True siblings sharing immediate parent `Ch I > B. Applicability` |
| `Ch I > B. Applicability` (45 tok)            | `Ch I > B. Applicability > 1. Banks` (80 tok) | **Yes** | `Ch I > B. Applicability` | Short parent intro followed by its own child                       |
| `Ch I > A. Definitions > 9. Vendor` (50 tok)  | `Ch I > B. Applicability > 1. Banks` (80 tok) | **No**  | Kept separate               | Different 2nd-level branches (`A` vs `B`)                      |

*Note: Even when `1. Banks` and `2. NBFCs` merge under `Ch I > B. Applicability`, their original 3rd-level heading text stays verbatim inside the chunk's `content`.*

---

### Step 3: Build Clean Parent Chunks (`~1,200` tokens)

Each section is packed greedily into one or more `ParentChunk` objects:

* **Under 1,200 tokens:** The whole section becomes one parent.
* **Over 1,200 tokens:** Split strictly on block boundaries (never mid-paragraph or mid-table-row). If a giant regulatory table exceeds 1,200 tokens and splits across two parents, its **2 Markdown header lines** are repeated at the top of the second parent.
* **Important internal design:** Step 3 returns `(ParentChunk, list[DocumentBlock])` pairs rather than just joined text. That lets Step 4 know with 100% certainty which blocks are `table` vs. `paragraph` without fragile Markdown regexes.

---

### Step 4A: Slice Prose Children + Overlap Firewall (`~350` tokens)

For each parent, we slice its blocks into `ChildChunk` objects:

1. **Prefix-first budgeting:** We measure the metadata prefix first (`prefix_tokens`), then set `body_budget = 350 - prefix_tokens`. This guarantees `prefix + body` stays within the 350-token target.
2. **Prose overlap (~50 tokens):** Consecutive prose/list children inside the same parent carry ~50 trailing tokens into the next child so sentences cut near a boundary don't lose meaning.
3. **Overlap firewall:** Whenever a `table` block arrives, the current prose buffer is flushed and `prev_prose_tail_tokens` is cleared. Prose overlap **never** bleeds into a table, and table rows **never** bleed into the prose after it.

**Example (Prose → Table → Prose inside one Parent):**

```text
Parent blocks: [Para 1 (200 tok), Para 2 (200 tok), Table (150 tok), Para 3 (180 tok)]

Emitted Children:
  Child 1: [Prefix] + Para 1
  Child 2: [Prefix] + (last 50 tokens of Para 1) + Para 2   <-- Overlap applied
  --- OVERLAP FIREWALL (table boundary) ---
  Child 3: [Prefix] + Table (intact, no prose bleed)        <-- No overlap
  --- OVERLAP FIREWALL (post-table) ---
  Child 4: [Prefix] + Para 3 (starts clean)                 <-- No overlap from table
```

---

### Step 4B: Table-Aware Splitting & Two-Tier Row Safety Net

Markdown tables are critical in contracts and regulations (SLAs, fee schedules, approval matrices). Slicing a table mid-row detaches numbers from their column headers and breaks retrieval.

When a table exceeds `body_budget`, `_split_markdown_table()` splits **strictly between rows** and repeats the **2 header lines** (`| Col A | Col B |` and `|---|---|`) on every split child.

To handle unusually large individual rows, we use a **two-tier safety net** (assuming `body_budget = 300`, `hard_cap = 750`, and a 20-token header):

**Input Table:**

```markdown
| Requirement | Compliance Obligation |
|---|---|
| 1.1 Data Residency | All payment data must be stored in India. |               <-- 30 tokens (Normal)
| 1.2 Breach Notice  | Notify ApexPay CISO within 24 hours of discovery. |       <-- 35 tokens (Normal)
| 1.3 Audit Rights   | <...420 tokens of detailed RBI inspection clauses...> |   <-- 420 tokens (Tier 1)
| 1.4 Sub-processors | <...900 tokens of multi-paragraph approval rules...> |    <-- 900 tokens (Tier 2)
```

**What the Chunker Emits:**

* **Child 1 (Normal rows packed together — 85 tokens):** Rows `1.1` and `1.2` fit inside `300`. Seeing oversized Row `1.3` flushes them first:

  ```markdown
  [CloudHost MSA 2024 | CloudHost | contract | Section 4 | p.4]
  | Requirement | Compliance Obligation |
  |---|---|
  | 1.1 Data Residency | All payment data must be stored in India. |
  | 1.2 Breach Notice  | Notify ApexPay CISO within 24 hours of discovery. |
  ```
* **Child 2 (Tier 1: Soft Overflow — 440 tokens + prefix):** Row `1.3` + header (`440` tokens) exceeds `300` but stays under `750`. We keep the row **100% intact** as its own child so column alignment stays valid:

  ```markdown
  [CloudHost MSA 2024 | CloudHost | contract | Section 4 | p.4]
  | Requirement | Compliance Obligation |
  |---|---|
  | 1.3 Audit Rights | <...all 420 tokens kept intact in one valid row...> |
  ```
* **Child 3 & Child 4 (Tier 2: Hard Fallback — 750 + 190 tokens):** Row `1.4` + header (`920` tokens) exceeds `750`. Only at this extreme threshold do we sub-split the row at `750 - 20 = 730` tokens, still repeating the 2 header lines on both slices. Even if search matches Child 4, it resolves `parent_id` and sends the LLM the full, unbroken parent table.

---

## 4. Contextual Prefixing: Why Child Only, Never Parent

A classic failure mode in enterprise RAG is pronoun/entity blindness. A contract clause often reads:

> *"The Vendor shall notify the Company within 24 hours of any confirmed security incident."*

Notice the word **"CloudHost"** never appears in that sentence. If a user asks *"What is CloudHost's breach notification SLA?"*, both BM25 and dense search can miss it.

**Our split strategy:**

* **`child_chunks.content` (Prefixed):**
  ```text
  [CloudHost Amendment 1 2026 | CloudHost | amendment | Section 2 > Breach SLA | p.1]
  The Vendor shall notify the Company within 24 hours of any confirmed security incident.
  ```

  Both `pg_search` (BM25) and `pgvector` (HNSW) immediately match `"CloudHost"`, `"amendment"`, and `"Breach SLA"`.
* **`parent_chunks.content` (Clean / Unprefixed):**
  ```text
  The Vendor shall notify the Company within 24 hours of any confirmed security incident.
  ```

  Keeping parents free of synthetic brackets ensures Week 3's LLM reads clean legal text and our **fuzzy post-generation citation verifier** matches verbatim quotes without false failures. Document metadata is passed separately in the LLM prompt wrapper.

---

## 5. Production Engineering Decisions

These are the design choices that separate a production pipeline from a prototype:

1. **Decoupled from Docling (Zero GPU Cost to Iterate):** `chunker.py` imports only `ParsedDocument` and `DocumentBlock`—never Docling or PyTorch. Re-tuning chunk sizes, overlap, or table rules across all 16 PDFs runs in milliseconds on CPU without reloading Docling into 2 GB VRAM.
2. **Deterministic IDs (`{doc_id}_p0001`, `{doc_id}_p0001_c0001`):** Instead of random UUIDs, IDs are predictable and human-readable. This makes debugging retrieval logs, diffing re-ingestion runs, and scoring Week 4 golden-dataset evals straightforward.
3. **Tokenizer Crash Protection (`disallowed_special=()`):** By default, `tiktoken.encode()` raises a `ValueError` if a document literally contains strings like `<|endoftext|>`. Passing `disallowed_special=()` makes ingestion resilient to arbitrary PDF text.
4. **Schema-First Contracts:** `ParentChunk` and `ChildChunk` map 1-to-1 to PostgreSQL columns (`page_start`/`page_end` on parents; single `page_num` INT on children, while the child's contextual prefix still displays `p.4-5` if a child crosses a page break).
5. **Strict 1-to-N Hierarchy:** Children are always sliced strictly *inside* a single parent. A child never straddles two parents, preserving clean foreign-key lineage and preventing duplicate parent context during retrieval deduplication.
6. **Prefix-Aware Budget Deduction:** Measuring the prefix before slicing prevents "budget creep" where a long regulatory section breadcrumb pushes every child 60–80 tokens over target.

---

## 6. Known Trade-Offs & Edge Cases

* **Tier 1/2 Table Row Token Count:** In `_split_markdown_table`, `hard_cap` (`750`) bounds `header + row` before adding the contextual prefix (~40–50 tokens). A worst-case oversized table row child can therefore reach ~800 tokens—well inside `qwen3-embedding:0.6b`'s 32K limit, and intentionally documented for unit test assertions.
* **Merged Section Breadcrumbs:** When two tiny sibling subsections merge, `section_title` generalizes to their immediate shared parent (e.g., `Ch I > B. Applicability`). The individual subsection titles remain intact in the chunk text for both BM25 and LLM citation.
* **Global `chunk_index`:** Increments sequentially (`0, 1, 2, ...`) across the entire document so adjacent chunks can always be ordered or inspected in reading order directly via SQL.
