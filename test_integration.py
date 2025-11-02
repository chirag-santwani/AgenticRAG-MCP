"""
Integration test for parser + chunker pipeline.

This script demonstrates the complete pipeline:
1. Parse SEC filings
2. Prepare for chunking
3. Chunk with AgenticChunker
4. Generate summaries (optional)
"""

from backend.data_pipeline.parser import SECFilingParser
from backend.data_pipeline.chunker import AgenticChunker
from backend.data_pipeline.metadata_enricher import ChunkMetadataEnricher
from pathlib import Path
import json


def test_parser_chunker_integration(
    ticker: str = "TSLA",
    filing_type: str = "10-K",
    max_docs: int = 1,
    generate_summaries: bool = False,
):
    """
    Test the complete parser -> chunker pipeline.

    Args:
        ticker: Stock ticker to test
        filing_type: Type of filing (10-K, 10-Q, 8-K)
        max_docs: Maximum number of documents to process
        generate_summaries: Whether to generate AI summaries
    """
    print("=" * 70)
    print("SEC FILING PARSER -> AGENTIC CHUNKER INTEGRATION TEST")
    print("=" * 70)

    # Step 1: Parse filings
    print(f"\n[1/4] Parsing {filing_type} filings for {ticker}...")
    parser = SECFilingParser()
    docs = parser.parse_filing_batch(ticker, filing_type)

    if not docs:
        print(f"❌ No documents found for {ticker} {filing_type}")
        return

    # Limit documents for testing
    docs = docs[:max_docs]
    print(f"✓ Parsed {len(docs)} document(s)")

    # Step 2: Prepare for chunking
    print(f"\n[2/4] Preparing documents for chunking...")
    all_segments = []
    for doc in docs:
        segments = parser.prepare_for_chunking(doc, use_sections=True)
        all_segments.extend(segments)
        print(f"  Document '{doc.get('file_name')}': {len(segments)} segments")

    print(f"✓ Total segments prepared: {len(all_segments)}")

    # Step 3: Create chunker and process
    print(f"\n[3/4] Chunking with AgenticChunker...")
    print(f"  Note: This will make OpenAI API calls")
    print(f"  Summaries enabled: {generate_summaries}")

    chunker = AgenticChunker(
        max_chunk_size=1000,
        min_chunk_size=200,
    )

    # Process a few segments as examples (not all to save API costs)
    test_segments = all_segments[:4]  # Test first 4 segments
    print(f"  Testing with first {len(test_segments)} segments")

    all_chunks = []
    for idx, segment in enumerate(test_segments):
        print(f"\n  Processing segment {idx + 1}/{len(test_segments)}:")
        print(f"    Section: {segment.get('metadata', {}).get('section', 'Unknown')}")
        print(f"    Text length: {len(segment.get('text', ''))} chars")

        chunks = chunker.process_document(
            text=segment["text"],
            metadata=segment["metadata"],
            context=segment.get("context", ""),
        )

        print(f"    ✓ Created {len(chunks)} chunks")

        # Optionally generate summaries
        if generate_summaries and chunks:
            print(f"    Generating summaries...")
            for chunk in chunks:
                summary = chunker.generate_chunk_summary(
                    chunk_text=chunk["text"],
                    filing_type=chunk.get("metadata", {}).get("filing_type", "Unknown"),
                    company=chunk.get("metadata", {}).get("ticker", "Unknown"),
                    section=chunk.get("metadata", {}).get("section", "Unknown"),
                    proposition_count=chunk.get("proposition_count", 0),
                )
                chunk["summary"] = summary
            print(f"    ✓ Generated {len(chunks)} summaries")

        all_chunks.extend(chunks)

    print(f"\n✓ Total chunks created: {len(all_chunks)}")

    # Step 4: Enrich metadata
    print(f"\n[4/5] Enriching chunk metadata...")
    enricher = ChunkMetadataEnricher()
    enriched_chunks = enricher.enrich_chunks_batch(all_chunks, show_progress=False)
    print(f"✓ Enriched {len(enriched_chunks)} chunks with metadata")

    # Step 5: Display results
    print(f"\n[5/5] Sample Results")
    print("=" * 70)

    if enriched_chunks:
        chunk = enriched_chunks[0]
        print(f"\nChunk 1 of {len(enriched_chunks)}:")
        print(f"  Base Metadata:")
        for key, value in chunk.get("metadata", {}).items():
            print(f"    - {key}: {value}")

        print(f"\n  Chunk Statistics:")
        print(f"    - Token count: {chunk.get('token_count', 0)}")
        print(f"    - Proposition count: {chunk.get('proposition_count', 0)}")

        # Show enriched metadata
        enriched_meta = chunk.get("enriched_metadata", {})
        if enriched_meta:
            print(f"\n  Enriched Metadata:")
            print(f"    - Chunk Type: {enriched_meta.get('chunk_type', 'N/A')}")
            print(f"    - Section Path: {enriched_meta.get('section_path', 'N/A')}")
            print(f"    - Is Forward-Looking: {enriched_meta.get('is_forward_looking', False)}")
            print(f"    - Risk Score: {enriched_meta.get('risk_score', 0):.2f}")

            fin_entities = enriched_meta.get('financial_entities', [])
            if fin_entities:
                print(f"\n    Financial Entities ({len(fin_entities)}):")
                for entity in fin_entities[:3]:
                    print(f"      • {entity['value']} ({entity['entity_type']})")

            temp_entities = enriched_meta.get('temporal_entities', [])
            if temp_entities:
                print(f"\n    Temporal Entities ({len(temp_entities)}):")
                for entity in temp_entities[:3]:
                    print(f"      • {entity['text']} ({entity['entity_type']})")

            tags = enriched_meta.get('semantic_tags', [])
            if tags:
                print(f"\n    Semantic Tags ({len(tags)}): {', '.join(tags[:5])}")

            metrics = enriched_meta.get('financial_metrics', [])
            if metrics:
                print(f"\n    Financial Metrics ({len(metrics)}): {', '.join(metrics[:3])}")

        print(f"\n  Propositions:")
        for i, prop in enumerate(chunk.get("propositions", [])[:5], 1):
            print(f"    {i}. {prop[:100]}{'...' if len(prop) > 100 else ''}")

        if "summary" in chunk:
            print(f"\n  AI-Generated Summary:")
            summary = chunk["summary"]
            print(f"    Topic: {summary.get('main_topic', 'N/A')}")
            print(f"    Time Period: {summary.get('time_period', 'N/A')}")
            print(f"    Key Metrics: {summary.get('key_metrics', [])[:3]}")
            print(f"    Tags: {summary.get('relevance_tags', [])}")

        print(f"\n  Search Text Preview:")
        search_text = chunk.get("search_text", chunk.get("text", ""))[:250]
        print(f"    {search_text}...")

        print(f"\n  Original Text Preview:")
        text_preview = chunk.get("text", "")[:200]
        print(f"    {text_preview}...")

    # Summary statistics
    print(f"\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Documents processed: {len(docs)}")
    print(f"Segments prepared: {len(all_segments)}")
    print(f"Segments chunked: {len(test_segments)}")
    print(f"Total chunks created: {len(enriched_chunks)}")

    if enriched_chunks:
        total_propositions = sum(c.get("proposition_count", 0) for c in enriched_chunks)
        total_tokens = sum(c.get("token_count", 0) for c in enriched_chunks)
        avg_props_per_chunk = total_propositions / len(enriched_chunks)
        avg_tokens_per_chunk = total_tokens / len(enriched_chunks)

        print(f"\nChunk Statistics:")
        print(f"  Total propositions: {total_propositions}")
        print(f"  Total tokens: {total_tokens}")
        print(f"  Avg propositions/chunk: {avg_props_per_chunk:.1f}")
        print(f"  Avg tokens/chunk: {avg_tokens_per_chunk:.1f}")

        # Count enriched metadata
        chunks_with_fin_data = sum(1 for c in enriched_chunks
                                   if c.get("enriched_metadata", {}).get("has_numerical_data", False))
        chunks_with_temporal = sum(1 for c in enriched_chunks
                                   if c.get("enriched_metadata", {}).get("has_temporal_data", False))
        chunks_forward_looking = sum(1 for c in enriched_chunks
                                     if c.get("enriched_metadata", {}).get("is_forward_looking", False))

        print(f"\nEnrichment Statistics:")
        print(f"  Chunks with financial data: {chunks_with_fin_data}")
        print(f"  Chunks with temporal data: {chunks_with_temporal}")
        print(f"  Forward-looking chunks: {chunks_forward_looking}")

    return enriched_chunks


def save_chunks_to_json(chunks, output_file: str = "chunks_output.json"):
    """Save chunks to JSON file for inspection."""
    # Convert chunks to serializable format
    serializable_chunks = []
    for chunk in chunks:
        chunk_copy = chunk.copy()
        # Remove non-serializable items if any
        if "metadata" in chunk_copy:
            chunk_copy["metadata"] = {
                k: str(v) for k, v in chunk_copy["metadata"].items()
            }
        serializable_chunks.append(chunk_copy)

    with open(output_file, "w") as f:
        json.dump(serializable_chunks, f, indent=2)

    print(f"\n✓ Saved {len(chunks)} chunks to {output_file}")


if __name__ == "__main__":
    import sys

    # Parse command line arguments
    ticker = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    filing_type = sys.argv[2] if len(sys.argv) > 2 else "10-K"
    generate_summaries = "--summaries" in sys.argv

    print(f"""
Configuration:
  Ticker: {ticker}
  Filing Type: {filing_type}
  Generate Summaries: {generate_summaries}

Usage:
  python test_integration.py [ticker] [filing_type] [--summaries]

Examples:
  python test_integration.py TSLA 10-K
  python test_integration.py TSLA 10-Q --summaries
    """)

    # Run integration test
    chunks = test_parser_chunker_integration(
        ticker=ticker,
        filing_type=filing_type,
        max_docs=1,
        generate_summaries=generate_summaries,
    )

    # Optionally save to file
    if chunks and "--save" in sys.argv:
        save_chunks_to_json(chunks, f"chunks_{ticker}_{filing_type}.json")

    print("\n" + "=" * 70)
    print("✓ Integration test completed successfully!")
    print("=" * 70)
