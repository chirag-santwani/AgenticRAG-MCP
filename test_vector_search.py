"""
Test Vector Search with Ingested Chunks

This script tests the vector search functionality with the ingested SEC filing chunks.
"""

import json
from backend.database.chunk_ingestion import ChunkIngestor
from backend.data_pipeline.embedder import ChunkEmbedder

def main():
    print("🔍 Testing Vector Search\n")

    # Initialize
    ingestor = ChunkIngestor()
    embedder = ChunkEmbedder()

    # Get index info
    print("📊 Index Information:")
    info = ingestor.get_index_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    # Test queries
    test_queries = [
        "What are the main risk factors for Tesla?",
        "Tell me about Tesla's revenue and financial performance",
        "What are Tesla's manufacturing capabilities?",
    ]

    for i, query_text in enumerate(test_queries, 1):
        print(f"\n{'='*70}")
        print(f"Query {i}: {query_text}")
        print(f"{'='*70}")

        # Generate embedding for query
        query_embedding = embedder.generate_embedding(query_text)

        # Search with no filters
        print("\n🔎 Top 3 Results (No Filters):")
        results = ingestor.search_chunks(query_embedding, top_k=3)

        for j, result in enumerate(results, 1):
            print(f"\n  Result {j}:")
            print(f"    Chunk ID: {result['chunk_id']}")
            print(f"    Ticker: {result['ticker']}")
            print(f"    Filing Type: {result['filing_type']}")
            print(f"    Section: {result['section']}")
            print(f"    Chunk Type: {result['chunk_type']}")
            print(f"    Score: {result['score']:.4f}")
            print(f"    Text: {result['text'][:150]}...")
            print(f"    Semantic Tags: {', '.join(result['semantic_tags'][:5])}")

        # Search with filters (10-K only)
        print("\n🔎 Top 3 Results (10-K Only):")
        results_10k = ingestor.search_chunks(
            query_embedding,
            top_k=3,
            filters={"filing_type": "10-K"}
        )

        for j, result in enumerate(results_10k, 1):
            print(f"\n  Result {j}:")
            print(f"    Chunk ID: {result['chunk_id']}")
            print(f"    Filing Type: {result['filing_type']}")
            print(f"    Section: {result['section']}")
            print(f"    Score: {result['score']:.4f}")
            print(f"    Text: {result['text'][:150]}...")

    # Test specific chunk retrieval
    print(f"\n{'='*70}")
    print("Testing Chunk Retrieval by ID")
    print(f"{'='*70}")

    if results:
        chunk_id = results[0]['chunk_id']
        chunk = ingestor.get_chunk(chunk_id)

        if chunk:
            print(f"\n✅ Retrieved Chunk: {chunk_id}")
            print(f"  Text: {chunk['text'][:200]}...")
            print(f"  Metadata:")
            for key, value in chunk['metadata'].items():
                if key not in ['semantic_tags', 'entities', 'financial_metrics', 'temporal_refs']:
                    print(f"    {key}: {value}")

    # Count chunks by filing type
    print(f"\n{'='*70}")
    print("Chunk Counts by Filing Type")
    print(f"{'='*70}")

    for filing_type in ["10-K", "10-Q", "8-K"]:
        count = ingestor.count_chunks(filters={"filing_type": filing_type})
        print(f"  {filing_type}: {count} chunks")


if __name__ == "__main__":
    main()
