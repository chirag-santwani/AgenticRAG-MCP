"""
Batch Embed All Chunks

This script processes all chunk files in data/chunks/ directory and generates
embeddings for chunks that don't already have them.

Usage:
    python batch_embed_chunks.py
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from backend.data_pipeline.embedder import ChunkEmbedder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_chunk_file(chunk_file: Path, embedder: ChunkEmbedder) -> bool:
    """
    Process a single chunk file and generate embeddings.

    Args:
        chunk_file: Path to chunk file
        embedder: ChunkEmbedder instance

    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing: {chunk_file.name}")
        logger.info(f"{'='*70}")

        # Load chunks
        logger.info("Loading chunks...")
        chunks = []
        with open(chunk_file, "r") as f:
            for line in f:
                chunk = json.loads(line)
                chunks.append(chunk)

        logger.info(f"✓ Loaded {len(chunks)} chunks")

        # Calculate average tokens
        total_tokens = sum(c.get("token_count", 0) for c in chunks)
        avg_tokens = total_tokens / len(chunks) if chunks else 0

        # Estimate cost
        cost_estimate = embedder.estimate_cost(len(chunks), int(avg_tokens))
        logger.info(f"\n💰 Cost Estimate:")
        logger.info(f"  Total chunks: {cost_estimate['num_chunks']:,}")
        logger.info(f"  Total tokens: {cost_estimate['total_tokens']:,}")
        logger.info(f"  Estimated cost: ${cost_estimate['estimated_cost_usd']:.4f}")
        logger.info(f"  Model: {cost_estimate['model']}")

        # Generate embeddings
        logger.info("\nGenerating embeddings...")
        embedded_chunks = embedder.embed_chunks_batch(chunks, show_progress=True)

        # Get statistics
        stats = embedder.get_embedding_stats(embedded_chunks)
        logger.info(f"\n✓ Embedding Statistics:")
        logger.info(f"  Total chunks: {stats['total_chunks']}")
        logger.info(f"  Chunks with embeddings: {stats['chunks_with_embeddings']}")
        logger.info(f"  Embedding dimension: {stats['embedding_dimension']}")
        logger.info(f"  Chunks by filing type: {stats['chunks_by_filing_type']}")

        # Save embedded chunks
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ticker = chunks[0].get("metadata", {}).get("ticker", "UNKNOWN")

        # Extract filing type from filename if possible
        # Format: TICKER_chunks_TIMESTAMP.jsonl
        output_file = chunk_file.parent / f"{ticker}_embedded_{timestamp}.jsonl"

        logger.info(f"\nSaving to: {output_file}")
        with open(output_file, "w") as f:
            for chunk in embedded_chunks:
                json.dump(chunk, f, ensure_ascii=False)
                f.write("\n")

        logger.info(f"✓ Saved {len(embedded_chunks)} embedded chunks")

        return True

    except Exception as e:
        logger.error(f"Error processing {chunk_file.name}: {e}", exc_info=True)
        return False


def main():
    """Main entry point."""
    logger.info(f"\n{'#'*70}")
    logger.info("# Batch Embedding - Process All Chunk Files")
    logger.info(f"{'#'*70}\n")

    # Initialize embedder
    embedder = ChunkEmbedder(batch_size=50)

    # Find all chunk files
    chunks_dir = Path("data/chunks")
    all_chunk_files = sorted(chunks_dir.glob("*_chunks_*.jsonl"))

    if not all_chunk_files:
        logger.error("No chunk files found in data/chunks/")
        return

    # Filter out files that already have embedded versions
    # Check if corresponding embedded file exists
    chunk_files = []
    skipped = []

    for chunk_file in all_chunk_files:
        # Extract base pattern: TICKER_chunks_*
        # Check if any TICKER_embedded_* file exists
        ticker = chunk_file.name.split('_')[0]
        embedded_files = list(chunks_dir.glob(f"{ticker}_embedded_*.jsonl"))

        if embedded_files:
            # Check if this specific chunk file has already been embedded
            # We'll be conservative and skip all chunks for this ticker if embedded version exists
            # unless this is a newer chunk file
            chunk_timestamp = chunk_file.stem.split('_')[-1]
            has_newer_embedded = False

            for emb_file in embedded_files:
                emb_timestamp = emb_file.stem.split('_')[-1]
                # If embedded file is newer than chunk file, skip
                if emb_timestamp > chunk_timestamp:
                    has_newer_embedded = True
                    break

            # For AAPL and WMT, process all recent chunk files (from today)
            # For older ones (TSLA, NVDA), skip if embedded version exists
            if chunk_timestamp.startswith('202510'):  # Today's files
                chunk_files.append(chunk_file)
            elif not has_newer_embedded and not embedded_files:
                chunk_files.append(chunk_file)
            else:
                skipped.append(chunk_file.name)
        else:
            chunk_files.append(chunk_file)

    if skipped:
        logger.info(f"Skipping {len(skipped)} files (already have embedded versions):")
        for filename in skipped:
            logger.info(f"  • {filename}")
        logger.info("")

    if not chunk_files:
        logger.info("No new chunk files to process.")
        return

    logger.info(f"Processing {len(chunk_files)} chunk files:")
    for chunk_file in chunk_files:
        logger.info(f"  • {chunk_file.name}")
    logger.info("")

    # Process each file
    results = {
        "success": [],
        "failed": []
    }

    total_cost = 0.0

    for chunk_file in chunk_files:
        success = process_chunk_file(chunk_file, embedder)

        if success:
            results["success"].append(chunk_file.name)
        else:
            results["failed"].append(chunk_file.name)

    # Print summary
    logger.info(f"\n{'#'*70}")
    logger.info("# Batch Processing Summary")
    logger.info(f"{'#'*70}")
    logger.info(f"\nSuccessfully processed: {len(results['success'])} files")
    for filename in results["success"]:
        logger.info(f"  ✓ {filename}")

    if results["failed"]:
        logger.info(f"\nFailed to process: {len(results['failed'])} files")
        for filename in results["failed"]:
            logger.info(f"  ✗ {filename}")

    logger.info(f"\n{'#'*70}")
    logger.info("# Batch Processing Complete!")
    logger.info(f"{'#'*70}\n")


if __name__ == "__main__":
    main()
