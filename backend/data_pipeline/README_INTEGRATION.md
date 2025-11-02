# Parser + Chunker Integration Guide

## Overview

This document describes how `parser.py` and `chunker.py` work together to process SEC filings into semantically coherent chunks ready for embedding and retrieval.

## Pipeline Architecture

```
┌─────────────────┐
│  SEC Filings    │
│  (HTML/XML)     │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  STEP 1: PARSING                    │
│  SECFilingParser                    │
│  - Extract text from HTML/XML       │
│  - Identify tables                  │
│  - Extract section headers          │
│  - Clean and normalize text         │
│  - Extract sections (MD&A, Risks)   │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  STEP 2: PREPARATION                │
│  prepare_for_chunking()             │
│  - Split by sections                │
│  - Attach metadata                  │
│  - Create context strings           │
│  - Organize segments                │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  STEP 3: PROPOSITION EXTRACTION     │
│  PropositionExtractor               │
│  - Extract atomic facts             │
│  - Preserve financial data          │
│  - Maintain context                 │
│  - Use GPT-4o-mini                  │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  STEP 4: INTELLIGENT CHUNKING       │
│  AgenticChunker                     │
│  - Group related propositions       │
│  - Determine chunk boundaries       │
│  - AI-powered semantic analysis     │
│  - Token-based size control         │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  STEP 5: SUMMARY GENERATION         │
│  generate_chunk_summary()           │
│  - Create searchable summaries      │
│  - Extract key metrics              │
│  - Tag for relevance                │
│  - Identify time periods            │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  Chunks Ready   │
│  for Embedding  │
└─────────────────┘
```

## Core Components

### 1. SECFilingParser

**Purpose**: Parse HTML/XML SEC filings into structured data.

**Key Methods**:
- `parse_html_filing()`: Parse single filing
- `parse_filing_batch()`: Parse all filings of a type
- `extract_sections()`: Extract specific sections (MD&A, Risk Factors, etc.)
- `extract_tables()`: Extract and structure table data
- `clean_text()`: Normalize and clean text

**Output**:
```python
{
    "full_text": "cleaned text",
    "markdown_text": "formatted markdown",
    "tables": [...],
    "headers": [...],
    "sections": {
        "management_discussion": {
            "text": "...",
            "length": 12345,
            "start_pos": 100,
            "end_pos": 12445
        }
    },
    "metadata": {
        "ticker": "TSLA",
        "filing_type": "10-K"
    }
}
```

### 2. prepare_for_chunking()

**Purpose**: Transform parsed documents into segments ready for chunking.

**Parameters**:
- `parsed_doc`: Output from `parse_html_filing()`
- `use_sections`: Split by sections (True) or use full text (False)
- `include_tables`: Whether to include table information

**Output**:
```python
[
    {
        "text": "section text content",
        "metadata": {
            "file_name": "primary-document.html",
            "ticker": "TSLA",
            "filing_type": "10-K",
            "section": "management_discussion"
        },
        "context": "10-K: management_discussion",
        "tables": [...],  # if include_tables=True
    }
]
```

### 3. AgenticChunker

**Purpose**: Create semantically coherent chunks using AI.

**Key Methods**:
- `process_document()`: Complete pipeline (extract + chunk)
- `extract_propositions()`: Break text into atomic facts
- `determine_chunk_placement()`: AI-powered boundary detection
- `generate_chunk_summary()`: Create rich metadata

**Output**:
```python
{
    "text": "combined proposition text",
    "propositions": ["prop1", "prop2", ...],
    "metadata": {
        "ticker": "TSLA",
        "filing_type": "10-K",
        "section": "management_discussion"
    },
    "token_count": 523,
    "proposition_count": 12,
    "chunk_index": 0,
    "total_chunks": 5,
    "summary": {  # if generate_summaries=True
        "main_topic": "...",
        "key_metrics": [...],
        "relevance_tags": [...]
    }
}
```

### 4. chunk_parsed_documents()

**Purpose**: Orchestrate the complete pipeline.

**Parameters**:
- `parsed_docs`: List of parsed documents
- `chunker`: AgenticChunker instance
- `use_sections`: Whether to chunk by sections
- `generate_summaries`: Whether to generate AI summaries

**Returns**: List of all chunks with metadata

## Usage Examples

### Example 1: Basic Pipeline

```python
from backend.data_pipeline.parser import SECFilingParser
from backend.data_pipeline.chunker import AgenticChunker

# Step 1: Parse filings
parser = SECFilingParser()
docs = parser.parse_filing_batch("TSLA", "10-K")

# Step 2: Create chunker
chunker = AgenticChunker(
    max_chunk_size=1000,
    min_chunk_size=200
)

# Step 3: Chunk documents
chunks = parser.chunk_parsed_documents(
    parsed_docs=docs,
    chunker=chunker,
    use_sections=True,
    generate_summaries=False
)

print(f"Created {len(chunks)} chunks")
```

### Example 2: With Summaries

```python
# Enable AI-generated summaries for better search
chunks = parser.chunk_parsed_documents(
    parsed_docs=docs,
    chunker=chunker,
    use_sections=True,
    generate_summaries=True  # ← Enable summaries
)

# Each chunk now has a summary
for chunk in chunks:
    print(chunk["summary"]["main_topic"])
    print(chunk["summary"]["key_metrics"])
    print(chunk["summary"]["relevance_tags"])
```

### Example 3: Custom Chunking

```python
from backend.data_pipeline.chunker import AgenticChunker

# Parse documents
docs = parser.parse_filing_batch("TSLA", "10-K")

# Prepare segments manually
all_chunks = []
for doc in docs:
    segments = parser.prepare_for_chunking(
        doc,
        use_sections=True,
        include_tables=True  # Include table information
    )

    # Process each segment
    chunker = AgenticChunker(max_chunk_size=1500)
    for segment in segments:
        chunks = chunker.process_document(
            text=segment["text"],
            metadata=segment["metadata"],
            context=segment["context"]
        )
        all_chunks.extend(chunks)

print(f"Total chunks: {len(all_chunks)}")
```

### Example 4: Section-Specific Processing

```python
# Parse documents
docs = parser.parse_filing_batch("TSLA", "10-K")

# Process only MD&A sections
mda_chunks = []
for doc in docs:
    if "sections" in doc:
        for section_name, section_data in doc["sections"].items():
            if section_name == "management_discussion":
                segment = {
                    "text": section_data["text"],
                    "metadata": {
                        **doc["metadata"],
                        "section": section_name
                    },
                    "context": f"10-K: MD&A"
                }

                chunker = AgenticChunker()
                chunks = chunker.process_document(
                    text=segment["text"],
                    metadata=segment["metadata"],
                    context=segment["context"]
                )
                mda_chunks.extend(chunks)

print(f"MD&A chunks: {len(mda_chunks)}")
```

## Integration Testing

### Run Complete Test

```bash
# Basic test
python test_integration.py TSLA 10-K

# With summaries
python test_integration.py TSLA 10-K --summaries

# Save output to JSON
python test_integration.py TSLA 10-K --save

# Different filing type
python test_integration.py TSLA 10-Q --summaries
```

### Test Output

The integration test provides:
- Document parsing statistics
- Segment preparation info
- Chunking progress
- Sample chunk with full details
- Summary statistics (tokens, propositions, etc.)

## Data Flow

### 1. Parsed Document Structure

```python
{
    "full_text": str,              # Cleaned full text
    "markdown_text": str,          # Markdown formatted
    "tables": List[Dict],          # Extracted tables
    "headers": List[Dict],         # Section headers
    "sections": Dict[str, Dict],   # Extracted sections
    "metadata": Dict[str, Any],    # Filing metadata
    "file_name": str,
    "file_path": str
}
```

### 2. Segment Structure

```python
{
    "text": str,                   # Text to chunk
    "metadata": {
        "ticker": str,
        "filing_type": str,
        "section": str,
        "file_name": str,
        ...
    },
    "context": str,                # Context for AI
    "tables": List[Dict],          # Optional
}
```

### 3. Chunk Structure

```python
{
    "text": str,                   # Combined propositions
    "propositions": List[str],     # Individual facts
    "metadata": Dict[str, Any],    # All metadata
    "token_count": int,
    "proposition_count": int,
    "chunk_index": int,
    "total_chunks": int,
    "summary": {                   # Optional
        "main_topic": str,
        "key_metrics": List[str],
        "filing_section": str,
        "relevance_tags": List[str],
        "time_period": str,
        "business_segments": List[str],
        "search_summary": str
    }
}
```

## Configuration

### Parser Configuration

```python
parser = SECFilingParser()

# Parse with section extraction
docs = parser.parse_filing_batch(
    ticker="TSLA",
    filing_type="10-K",
    base_path=Path("data/filings"),
    extract_sections=True  # Extract sections
)
```

### Chunker Configuration

```python
chunker = AgenticChunker(
    model="gpt-4o-mini",       # Model to use
    max_chunk_size=1000,       # Max tokens per chunk
    min_chunk_size=200,        # Min tokens before split decision
)
```

### Prompt Configuration

```python
from backend.data_pipeline.prompts import PROMPT_CONFIG

# Adjust temperatures
PROMPT_CONFIG["proposition_extraction"]["temperature"] = 0.05
PROMPT_CONFIG["chunk_determination"]["temperature"] = 0.15
PROMPT_CONFIG["chunk_summary"]["temperature"] = 0.25
```

## Performance Considerations

### API Costs (GPT-4o-mini)

Per document (typical 10-K):
- **Proposition Extraction**: ~20-30 calls × $0.0001 = $0.002-0.003
- **Chunk Determination**: ~50-100 calls × $0.00005 = $0.0025-0.005
- **Summaries**: ~10-20 calls × $0.0002 = $0.002-0.004

**Total per document**: ~$0.007-0.012 (with summaries)

### Processing Time

Per document (typical 10-K):
- **Parsing**: 5-10 seconds
- **Proposition Extraction**: 30-60 seconds
- **Chunking**: 60-120 seconds
- **Summaries**: 20-40 seconds

**Total**: 2-4 minutes per document

### Optimization Tips

1. **Batch Processing**: Process multiple documents in parallel
2. **Skip Summaries**: Disable for faster processing
3. **Cache Propositions**: Cache extracted propositions
4. **Limit Sections**: Process only important sections
5. **Adjust Chunk Sizes**: Larger chunks = fewer API calls

## Best Practices

### 1. Section Selection

Focus on most relevant sections:
```python
relevant_sections = [
    "management_discussion",
    "risk_factors",
    "business",
    "financial_statements"
]

# Filter segments
segments = [
    s for s in segments
    if s["metadata"]["section"] in relevant_sections
]
```

### 2. Error Handling

```python
try:
    chunks = parser.chunk_parsed_documents(
        parsed_docs=docs,
        chunker=chunker,
        use_sections=True
    )
except Exception as e:
    logger.error(f"Chunking failed: {e}")
    # Fallback to traditional chunking
    from backend.data_pipeline.chunker import TextChunker
    text_chunker = TextChunker()
    chunks = text_chunker.chunk_documents(docs)
```

### 3. Metadata Enrichment

```python
# Add custom metadata
for chunk in chunks:
    chunk["metadata"]["processed_date"] = datetime.now().isoformat()
    chunk["metadata"]["chunking_method"] = "agentic"
    chunk["metadata"]["model_version"] = "gpt-4o-mini"
```

### 4. Quality Validation

```python
def validate_chunks(chunks):
    """Validate chunk quality."""
    for chunk in chunks:
        # Check size
        if chunk["token_count"] > 1500:
            logger.warning(f"Chunk too large: {chunk['token_count']} tokens")

        # Check propositions
        if chunk["proposition_count"] < 2:
            logger.warning("Chunk has very few propositions")

        # Check metadata
        required_fields = ["ticker", "filing_type", "section"]
        for field in required_fields:
            if field not in chunk["metadata"]:
                logger.error(f"Missing metadata field: {field}")
```

## Troubleshooting

### Issue: Empty Chunks

**Cause**: Text too short or no propositions extracted
**Solution**: Check section text length, validate API responses

### Issue: Chunks Too Large

**Cause**: Max chunk size too high or propositions not splitting
**Solution**: Reduce `max_chunk_size` parameter

### Issue: Poor Chunk Boundaries

**Cause**: AI making incorrect grouping decisions
**Solution**: Adjust `min_chunk_size` or review prompt configuration

### Issue: API Errors

**Cause**: Rate limits, invalid API key, or network issues
**Solution**: Add retry logic, check API key, implement exponential backoff

## Next Steps

After chunking:
1. **Generate Embeddings**: Use `text-embedding-3-large`
2. **Store in Vector DB**: Redis with vector similarity search
3. **Build Retrieval System**: Semantic search with metadata filtering
4. **Create RAG Pipeline**: Combine with LLM for Q&A

See other documentation:
- `README_PROMPTS.md`: Prompt engineering details
- `chunker.py`: Chunking implementation
- `parser.py`: Parsing implementation
