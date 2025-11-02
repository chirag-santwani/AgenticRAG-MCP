# SEC Filing Processing Pipeline

## Overview

Complete end-to-end pipeline for processing SEC filings from download to enriched chunks ready for embedding.

## Pipeline Steps

```
┌─────────────────────────────────────────────────────────────────┐
│                    SEC FILING PIPELINE                          │
└─────────────────────────────────────────────────────────────────┘

Step 1: DOWNLOAD
├─ Download 10-K (last 2 years)
├─ Download 10-Q (last 8 quarters)
└─ Download 8-K (last 6 months)
    ↓
Step 2: PARSE
├─ Extract text from HTML/XML
├─ Identify tables and headers
├─ Extract sections (MD&A, Risks, etc.)
└─ Clean and normalize text
    ↓
Step 3: CHUNK
├─ Extract atomic propositions (GPT-4o-mini)
├─ Group into semantic chunks (AI-powered)
└─ Maintain coherence and context
    ↓
Step 4: ENRICH
├─ Extract financial entities ($, %, ratios)
├─ Identify temporal data (dates, quarters, years)
├─ Tag with semantic topics
├─ Classify chunk type
├─ Analyze risk sentiment
└─ Generate search-optimized text
    ↓
Step 5: SAVE
├─ Save chunks to data/chunks/
├─ Generate summary statistics
└─ Store in JSON Lines format
```

## Quick Start

### Basic Usage

```bash
# Process all filing types for a company
python process_sec_filings.py --ticker NVDA

# Process only 10-K filings
python process_sec_filings.py --ticker NVDA --filing-types 10-K

# Include AI-generated summaries (slower, costs API credits)
python process_sec_filings.py --ticker NVDA --summaries

# Save as regular JSON instead of JSONL
python process_sec_filings.py --ticker NVDA --format json
```

### Advanced Usage

```bash
# Custom directories
python process_sec_filings.py --ticker NVDA \
    --filings-dir /custom/path/filings \
    --chunks-dir /custom/path/chunks

# Multiple filing types
python process_sec_filings.py --ticker NVDA \
    --filing-types 10-K 10-Q

# Complete example with all options
python process_sec_filings.py --ticker NVDA \
    --filing-types 10-K 10-Q 8-K \
    --summaries \
    --format jsonl \
    --filings-dir data/filings \
    --chunks-dir data/chunks
```

## Output Structure

### Directory Layout

```
data/
├── filings/                          # Raw SEC filings
│   └── sec-edgar-filings/
│       └── TSLA/
│           ├── 10-K/
│           │   ├── 0001628280-24-002390/
│           │   │   └── primary-document.html
│           │   └── 0001628280-25-003063/
│           │       └── primary-document.html
│           ├── 10-Q/
│           │   └── ...
│           └── 8-K/
│               └── ...
│
└── chunks/                           # Processed chunks
    ├── TSLA_chunks_20251023_181152.jsonl
    └── TSLA_summary_20251023_181152.json
```

### Chunk File Format (JSONL)

Each line is a complete JSON object:

```json
{
  "text": "Item 1A is titled 'Risk Factors'...",
  "propositions": [
    "Item 1A is titled 'Risk Factors'",
    "Item 1B is titled 'Unresolved Staff Comments'"
  ],
  "metadata": {
    "ticker": "TSLA",
    "filing_type": "10-K",
    "section": "risk_factors",
    "file_name": "primary-document.html"
  },
  "token_count": 41,
  "proposition_count": 4,
  "chunk_index": 0,
  "total_chunks": 35,
  "enriched_metadata": {
    "financial_entities": [],
    "temporal_entities": [],
    "companies_mentioned": [],
    "chunk_type": "risk_factor",
    "semantic_tags": ["risks", "regulation"],
    "is_forward_looking": false,
    "risk_score": 0.15,
    "section_path": "10-K > Risk Factors",
    "has_numerical_data": false
  },
  "search_text": "Section: 10-K > Risk Factors | Company: TSLA | ..."
}
```

### Summary File Format

```json
{
  "ticker": "TSLA",
  "timestamp": "2025-10-23T18:11:52.533790",
  "total_chunks": 35,
  "total_propositions": 307,
  "total_tokens": 5285,
  "chunks_by_filing_type": {
    "10-K": 35
  },
  "chunks_by_section": {
    "risk_factors": 2,
    "management_discussion": 5,
    "material_events": 17
  },
  "enrichment_stats": {
    "chunks_with_financial_data": 2,
    "chunks_with_temporal_data": 0,
    "forward_looking_chunks": 21
  },
  "chunks_by_type": {
    "risk_factor": 7,
    "forward_looking_statement": 16,
    "quantitative_narrative": 11
  },
  "top_semantic_tags": {
    "risks": 24,
    "regulation": 16,
    "revenue": 7
  }
}
```

## Features

### 1. Intelligent Chunking

- **Proposition-based**: Breaks text into atomic facts
- **AI-powered boundaries**: Uses GPT-4o-mini to determine semantic coherence
- **Context preservation**: Maintains relationships between related information
- **Size control**: Min/max token limits with smart splitting

### 2. Rich Metadata

- **Financial entities**: Monetary values, percentages, ratios (normalized)
- **Temporal data**: Fiscal years, quarters, dates
- **Semantic tags**: 14 topic categories (revenue, risks, competition, etc.)
- **Classification**: 8 chunk types (risk_factor, financial_data, etc.)
- **Risk analysis**: Sentiment scoring for risk-related content
- **Search optimization**: Enhanced text for semantic retrieval

### 3. Flexible Output

- **JSONL format**: One chunk per line for easy streaming
- **JSON format**: Standard JSON array
- **Summary stats**: Separate summary file with aggregations
- **Preserves structure**: All metadata flows through pipeline

## Performance

### Typical Processing Times

| Filing Type | Documents | Parsing | Chunking | Enrichment | Total |
|-------------|-----------|---------|----------|------------|-------|
| 10-K (1 doc) | 1 | ~10s | ~200s | ~5s | ~4 min |
| 10-Q (8 docs) | 8 | ~80s | ~1600s | ~40s | ~30 min |
| 8-K (9 docs) | 9 | ~90s | ~1800s | ~45s | ~35 min |

### API Costs (GPT-4o-mini)

Per 10-K document (typical):
- Proposition extraction: ~$0.05-0.10
- Chunk boundary decisions: ~$0.10-0.20
- Optional summaries: ~$0.05-0.10

**Total cost per 10-K**: ~$0.15-0.40

### Storage Requirements

| Filing Type | Raw HTML | Chunks (JSONL) | Compression |
|-------------|----------|----------------|-------------|
| 10-K | ~5-10 MB | ~500-1000 KB | ~10-20x |
| 10-Q | ~2-5 MB | ~200-500 KB | ~10-20x |
| 8-K | ~100-500 KB | ~10-50 KB | ~10x |

## Command-Line Options

```bash
python process_sec_filings.py [OPTIONS]

Required:
  --ticker TICKER           Stock ticker symbol (e.g., NVDA, TSLA, AAPL)

Optional:
  --filing-types TYPE [TYPE...]
                           Filing types to process (default: 10-K 10-Q 8-K)
                           Options: 10-K, 10-Q, 8-K

  --summaries              Generate AI summaries for chunks
                           (slower, costs additional API credits)

  --format FORMAT          Output format for chunks
                           Options: json, jsonl (default: jsonl)

  --filings-dir PATH       Directory for raw filings
                           (default: data/filings)

  --chunks-dir PATH        Directory for processed chunks
                           (default: data/chunks)
```

## Example Session

```bash
$ python process_sec_filings.py --ticker TSLA --filing-types 10-K

======================================================================
SEC FILING PROCESSING PIPELINE - TSLA
======================================================================
Started at: 2025-10-23 18:06:11

======================================================================
STEP 1: DOWNLOADING SEC FILINGS
======================================================================
Downloading 10-K for TSLA
✓ Download complete
  10-K: 2 filings

======================================================================
STEP 2: PARSING SEC FILINGS
======================================================================
Parsing 10-K filings...
✓ Parsed 2 10-K document(s)
  Sample document:
    File: primary-document.html
    Text length: 415027 chars
    Tables: 86
    Sections: 18

✓ Total documents parsed: 2

======================================================================
STEP 3: CHUNKING DOCUMENTS
======================================================================
Generate AI summaries: False

Processing 10-K documents...
Chunking document 1/2: primary-document.html
  Found 18 segments to chunk
  Processing segment 1/18: business
    Created 0 chunks
  ...

✓ Created 35 chunks from 10-K
✓ Total chunks created: 35
  Total propositions: 307
  Total tokens: 5285
  Avg propositions/chunk: 8.8
  Avg tokens/chunk: 151.0

======================================================================
STEP 4: ENRICHING CHUNK METADATA
======================================================================
✓ Enriched 35 chunks
  Chunks with financial data: 2
  Chunks with temporal data: 0
  Forward-looking chunks: 21

  Chunks by type:
    business_description: 1
    forward_looking_statement: 16
    quantitative_narrative: 11
    risk_factor: 7

======================================================================
STEP 5: SAVING PROCESSED CHUNKS
======================================================================
Saving to: data/chunks/TSLA_chunks_20251023_181152.jsonl
✓ Saved 35 chunks
  File size: 0.12 MB
  Format: jsonl
✓ Saved summary to: TSLA_summary_20251023_181152.json

======================================================================
PIPELINE COMPLETED SUCCESSFULLY
======================================================================
Duration: 265.6 seconds (4.4 minutes)
Output: data/chunks/TSLA_chunks_20251023_181152.jsonl
Chunks created: 35
```

## Reading Chunk Files

### Python

```python
import json

# Read JSONL file
chunks = []
with open("data/chunks/TSLA_chunks_20251023_181152.jsonl", "r") as f:
    for line in f:
        chunk = json.loads(line)
        chunks.append(chunk)

print(f"Loaded {len(chunks)} chunks")

# Access chunk data
for chunk in chunks[:5]:
    print(f"Chunk {chunk['chunk_index']}: {chunk['text'][:100]}")
    print(f"  Section: {chunk['metadata']['section']}")
    print(f"  Type: {chunk['enriched_metadata']['chunk_type']}")
    print(f"  Tags: {chunk['enriched_metadata']['semantic_tags']}")
```

### Load Summary

```python
with open("data/chunks/TSLA_summary_20251023_181152.json", "r") as f:
    summary = json.load(f)

print(f"Ticker: {summary['ticker']}")
print(f"Total chunks: {summary['total_chunks']}")
print(f"Chunks by type: {summary['chunks_by_type']}")
print(f"Top tags: {summary['top_semantic_tags']}")
```

### Filter Chunks

```python
# Find risk-related chunks
risk_chunks = [
    c for c in chunks
    if c['enriched_metadata']['chunk_type'] == 'risk_factor'
]

# Find chunks with financial data
financial_chunks = [
    c for c in chunks
    if c['enriched_metadata']['has_numerical_data']
]

# Find forward-looking statements
forward_looking = [
    c for c in chunks
    if c['enriched_metadata']['is_forward_looking']
]

# Find chunks about specific topics
revenue_chunks = [
    c for c in chunks
    if 'revenue' in c['enriched_metadata']['semantic_tags']
]
```

## Next Steps

After processing chunks:

1. **Generate Embeddings**: Use `text-embedding-3-large` on `search_text` field
2. **Store in Vector DB**: Load into Redis with vector similarity search
3. **Build RAG System**: Query with semantic search + metadata filters
4. **Create UI**: Build Streamlit interface for querying

## Troubleshooting

### No Filings Downloaded

**Issue**: `Downloaded 0 10-K filings`
**Cause**: Ticker not found or no filings available
**Solution**: Check ticker symbol, verify on SEC EDGAR website

### API Rate Limits

**Issue**: `429 Too Many Requests`
**Cause**: OpenAI rate limiting
**Solution**: Add delays between requests, reduce batch size

### Out of Memory

**Issue**: Process crashes during chunking
**Cause**: Large documents exceeding memory
**Solution**: Process fewer documents at once, increase system RAM

### Empty Propositions

**Issue**: `No propositions extracted`
**Cause**: Text too short or API errors
**Solution**: Check text content, verify API key validity

## Environment Requirements

- Python 3.10+
- OpenAI API key (in `.env` file)
- SEC EDGAR User-Agent (in `.env` file)
- ~2GB RAM for processing
- ~1GB disk space per ticker

## Dependencies

See `requirements.txt`:
- sec-edgar-downloader: Filing downloads
- beautifulsoup4 + lxml: HTML parsing
- openai: GPT-4o-mini for chunking
- pandas: Table extraction
- tiktoken: Token counting

## License

See LICENSE file for details.

## Support

For issues or questions:
1. Check documentation in `backend/data_pipeline/`
2. Review example output files
3. Check logs for error messages
