"""
Test script for ChunkEmbedder - generates embeddings for Tesla chunks
"""
import json
from pathlib import Path
from backend.data_pipeline.embedder import ChunkEmbedder
from datetime import datetime

def main():
    # Load enriched chunks
    chunks_dir = Path("data/chunks")

    # Find latest JSONL file
    chunk_files = sorted(chunks_dir.glob("*_chunks_*.jsonl"))
    if not chunk_files:
        print("No chunk files found in data/chunks/")
        return

    latest_file = chunk_files[-1]
    print(f"Loading chunks from: {latest_file}")

    # Read chunks
    chunks = []
    with open(latest_file, "r") as f:
        for line in f:
            chunk = json.loads(line)
            chunks.append(chunk)

    print(f"Loaded {len(chunks)} chunks")

    # Initialize embedder
    embedder = ChunkEmbedder(batch_size=50)

    # Estimate cost
    avg_tokens = sum(c.get("token_count", 0) for c in chunks) / len(chunks)
    cost_estimate = embedder.estimate_cost(len(chunks), int(avg_tokens))
    print(f"\n💰 Cost Estimate:")
    print(f"  Total tokens: {cost_estimate['total_tokens']:,}")
    print(f"  Estimated cost: ${cost_estimate['estimated_cost_usd']}")
    print(f"  Model: {cost_estimate['model']}")

    # Generate embeddings (auto-proceed)
    print("\nGenerating embeddings...")
    embedded_chunks = embedder.embed_chunks_batch(chunks, show_progress=True)

    # Get statistics
    stats = embedder.get_embedding_stats(embedded_chunks)
    print(f"\n✓ Embedding Statistics:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Chunks with embeddings: {stats['chunks_with_embeddings']}")
    print(f"  Embedding dimension: {stats['embedding_dimension']}")
    print(f"  Model: {stats['model_used']}")

    # Show sample embedded chunk
    if embedded_chunks:
        sample = embedded_chunks[0]
        print(f"\n📝 Sample Embedded Chunk:")
        print(f"  Chunk ID: {sample['chunk_id']}")
        print(f"  Ticker: {sample['metadata']['ticker']}")
        print(f"  Filing Type: {sample['metadata']['filing_type']}")
        print(f"  Section: {sample['metadata']['section']}")
        print(f"  Chunk Type: {sample['metadata']['chunk_type']}")
        print(f"  Propositions: {sample['metadata']['proposition_count']}")
        print(f"  Embedding dimension: {len(sample['embedding'])}")
        print(f"  Has financial data: {sample['metadata']['has_numerical_data']}")
        print(f"  Forward looking: {sample['metadata']['is_forward_looking']}")
        print(f"  Semantic tags: {', '.join(sample['metadata']['semantic_tags'][:5])}")

    # Save embedded chunks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticker = chunks[0].get("metadata", {}).get("ticker", "UNKNOWN")
    output_file = chunks_dir / f"{ticker}_embedded_{timestamp}.jsonl"

    print(f"\n💾 Saving to: {output_file}")
    with open(output_file, "w") as f:
        for chunk in embedded_chunks:
            json.dump(chunk, f, ensure_ascii=False)
            f.write("\n")

    # Save statistics
    stats_file = chunks_dir / f"{ticker}_embedding_stats_{timestamp}.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"✓ Saved {len(embedded_chunks)} embedded chunks ({file_size_mb:.2f} MB)")
    print(f"✓ Saved statistics to: {stats_file.name}")

if __name__ == "__main__":
    main()
