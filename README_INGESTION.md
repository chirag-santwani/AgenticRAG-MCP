# Redis Vector Database Ingestion

Complete guide for ingesting embedded SEC filing chunks into Redis vector database via MCP server.

## Overview

The ingestion pipeline stores embedded chunks in Redis with comprehensive metadata and vector embeddings for semantic search.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 REDIS VECTOR STORE (Cloud)                  │
└─────────────────────────────────────────────────────────────┘
                              ↑
                              │
                    ┌─────────┴─────────┐
                    │   MCP Server      │
                    │  (Docker)         │
                    └─────────┬─────────┘
                              │
                    ┌─────────┴─────────┐
                    │  ChunkIngestor    │
                    │  (Python)         │
                    └─────────┬─────────┘
                              │
                    ┌─────────┴─────────┐
                    │ Embedded Chunks   │
                    │   (JSONL File)    │
                    └───────────────────┘
```

## Redis Index Schema

### Vector Field
- **embedding**: 3072-dimensional vector (text-embedding-3-large)
  - Algorithm: HNSW (Hierarchical Navigable Small World)
  - Distance Metric: COSINE
  - Initial Capacity: 200 (optimized for Redis Cloud)

### Text Fields (Searchable)
- **text**: Original chunk text
- **search_text**: Search-optimized text (higher weight)
- **chunk_summary**: LLM-generated summary

### Tag Fields (Exact Match Filtering)
- **chunk_id**: Unique identifier
- **ticker**: Stock symbol (e.g., TSLA)
- **filing_type**: 10-K, 10-Q, or 8-K
- **section**: Section name (e.g., risk_factors, management_discussion)
- **chunk_type**: risk_factor, management_discussion, financial_data, etc.
- **semantic_tags**: Pipe-separated tags (e.g., risks|revenue|growth)
- **entities**: Companies mentioned
- **financial_metrics**: Financial metrics present (e.g., revenue|margin)
- **temporal_refs**: Time periods referenced

### Numeric Fields
- **proposition_count**: Number of propositions in chunk
- **token_count**: Token count
- **risk_score**: Risk sentiment score (0.0 to 1.0)
- **has_numerical_data**: Boolean (0/1)
- **is_forward_looking**: Boolean (0/1)

## Usage

### 1. Create Index and Ingest Chunks

```python
from backend.database.chunk_ingestion import ChunkIngestor

# Initialize ingestor
ingestor = ChunkIngestor(
    index_name="sec_filings_idx",
    vector_dim=3072,
    batch_size=100
)

# Create index (with optional drop of existing index)
ingestor.create_index(drop_existing=True)

# Ingest chunks from file
stats = ingestor.ingest_chunks_from_file(
    "data/chunks/TSLA_embedded_20251023_183951.jsonl"
)

print(f"Ingested: {stats['ingested']}")
print(f"Failed: {stats['failed']}")
```

### 2. Vector Semantic Search

```python
from backend.data_pipeline.embedder import ChunkEmbedder

# Generate query embedding
embedder = ChunkEmbedder()
query = "What are Tesla's main risk factors?"
query_embedding = embedder.generate_embedding(query)

# Search without filters
results = ingestor.search_chunks(
    query_embedding,
    top_k=5
)

# Search with filters (10-K only)
results_10k = ingestor.search_chunks(
    query_embedding,
    top_k=5,
    filters={"filing_type": "10-K"}
)

# Search with multiple filters
results_filtered = ingestor.search_chunks(
    query_embedding,
    top_k=5,
    filters={
        "ticker": "TSLA",
        "filing_type": "10-K",
        "section": "risk_factors"
    }
)

# Results format
for result in results:
    print(f"Chunk ID: {result['chunk_id']}")
    print(f"Score: {result['score']:.4f}")
    print(f"Text: {result['text']}")
```

### 3. Retrieve Specific Chunk

```python
# Get chunk by ID
chunk = ingestor.get_chunk("TSLA_10-K_risk_factors_0_79ddc3")

print(f"Text: {chunk['text']}")
print(f"Metadata: {chunk['metadata']}")
print(f"Propositions: {chunk['propositions']}")
```

### 4. Index Management

```python
# Get index information
info = ingestor.get_index_info()
print(f"Total documents: {info['num_docs']}")
print(f"Index size: {info['vector_index_sz_mb']} MB")

# Count chunks
total = ingestor.count_chunks()
tsla_10k = ingestor.count_chunks(filters={"ticker": "TSLA", "filing_type": "10-K"})

# Delete index
ingestor.delete_index(delete_documents=True)
```

## Command-Line Usage

Run the ingestion script:

```bash
python -m backend.database.chunk_ingestion
```

This will:
1. Connect to Redis via MCP server
2. Create the vector search index
3. Find the latest embedded chunks file in `data/chunks/`
4. Ingest all chunks in batches
5. Display statistics

## Sample Output

```
INFO:Initialized ChunkIngestor with index: sec_filings_idx
INFO:Vector dimension: 3072
INFO:✓ Connected to Redis

Creating index...
INFO:✓ Index sec_filings_idx created successfully
INFO:  Vector dimension: 3072
INFO:  Distance metric: COSINE

Ingesting chunks from: data/chunks/TSLA_embedded_20251023_183951.jsonl
INFO:Loaded 104 chunks
INFO:Ingesting 104 chunks into Redis

Ingesting chunks: 100%|██████████| 2/2 [00:00<00:00,  6.86it/s]

INFO:✓ Ingestion complete
INFO:  Total ingested: 104
INFO:  Total failed: 0

Index Information:
  index_name: sec_filings_idx
  num_docs: 104
  num_terms: 1620
  num_records: 11054
  inverted_sz_mb: 0.26
  vector_index_sz_mb: 3.01
```

## Vector Search Results Example

Query: "What are the main risk factors for Tesla?"

```
Result 1:
  Chunk ID: TSLA_10-Q_risk_factors_73_52e82f
  Ticker: TSLA
  Filing Type: 10-Q
  Section: risk_factors
  Chunk Type: risk_factor
  Score: 0.5372
  Text: Item 1A discusses risk factors...
  Semantic Tags: revenue, risks
```

## Configuration

### Redis Connection (.env)

```env
REDIS_HOST=redis-19114.c239.us-east-1-2.ec2.redns.redis-cloud.com
REDIS_PORT=19114
REDIS_PASSWORD=your_password_here
REDIS_DB=0
```

### Vector Index Parameters

```python
ChunkIngestor(
    index_name="sec_filings_idx",    # Index name
    vector_dim=3072,                 # Embedding dimension
    batch_size=100                   # Chunks per batch
)
```

### Search Parameters

```python
search_chunks(
    query_embedding,
    top_k=5,                         # Number of results
    filters={                        # Optional filters
        "ticker": "TSLA",
        "filing_type": "10-K",
        "section": "risk_factors"
    }
)
```

## Performance

### Ingestion Speed
- **104 chunks**: ~0.3 seconds
- **Batch size**: 100 chunks per pipeline
- **Processing rate**: ~350 chunks/second

### Storage
- **104 chunks**:
  - Vector index: 3.0 MB
  - Inverted index: 0.26 MB
  - Total: ~3.26 MB

### Search Speed
- **Vector similarity search**: ~50-100ms per query
- **Filtered search**: ~50-150ms per query
- **KNN with k=5**: Typically <100ms

## Filter Syntax

### Single Filter
```python
filters={"ticker": "TSLA"}
```

### Multiple Filters (AND)
```python
filters={
    "ticker": "TSLA",
    "filing_type": "10-K",
    "section": "risk_factors"
}
```

### Tag Array Filters
```python
# Search for chunks with specific semantic tags
filters={"semantic_tags": ["risks", "revenue"]}
```

## Chunk ID Format

Format: `{ticker}_{filing_type}_{section}_{index}_{hash}`

Examples:
- `TSLA_10-K_risk_factors_0_79ddc3`
- `TSLA_10-Q_management_discussion_38_5c8540`
- `TSLA_8-K_full_document_5_abc123`

## Error Handling

### Redis Connection Error
```python
if not redis_client.ping():
    print("Cannot connect to Redis. Check MCP server.")
```

### Index Already Exists
```python
# Drop and recreate
ingestor.create_index(drop_existing=True)

# Or reuse existing
ingestor.create_index(drop_existing=False)
```

### Ingestion Errors
```python
stats = ingestor.ingest_chunks(chunks)
if stats['failed'] > 0:
    print(f"Failed to ingest {stats['failed']} chunks")
```

## Index Limits (Redis Cloud Free Tier)

- **INITIAL_CAP**: 200 (reduced from 10,000)
- **Max vectors**: Depends on memory allocation
- **Vector dimension**: 3072 (text-embedding-3-large)

## Next Steps

1. **Scale to Multiple Tickers**: Process and ingest chunks for multiple companies
2. **Implement RAG System**: Build query interface with retrieval and generation
3. **Add Hybrid Search**: Combine vector search with keyword matching
4. **Build UI**: Create Streamlit interface for searching filings
5. **Add Caching**: Implement query result caching for performance
6. **Monitor Usage**: Track search queries and popular topics

## Files

- `backend/database/chunk_ingestion.py`: Main ingestion module
- `backend/database/redis_client.py`: Redis client wrapper
- `backend/database/vector_store.py`: Legacy vector store (superseded)
- `test_vector_search.py`: Example search queries
- `.env`: Redis connection configuration

## Troubleshooting

### "Vector index initial capacity exceeded server limit"
- Reduce `INITIAL_CAP` parameter in `create_index()`
- Current setting: 200 (optimized for Redis Cloud)

### "Syntax error at offset X near 10"
- Hyphens in tag values need escaping
- Already handled in `search_chunks()` method

### "Cannot decode byte"
- Embedding data is binary (FLOAT32 bytes)
- Use `decode_responses=False` for raw embedding retrieval

## Summary

✅ **Completed:**
- Created comprehensive Redis index schema
- Implemented batch ingestion with progress tracking
- Added vector semantic search with filters
- Tested with 104 Tesla SEC filing chunks
- Achieved 100% successful ingestion
- Verified vector search functionality

📊 **Ingested Data:**
- 104 chunks (TSLA 10-K, 10-Q, 8-K filings)
- 3072-dim embeddings per chunk
- Comprehensive metadata for filtering
- ~3.26 MB total index size

🔍 **Search Capabilities:**
- Semantic similarity search
- Metadata filtering (ticker, filing type, section, etc.)
- Top-K retrieval with scores
- Sub-100ms query response time
