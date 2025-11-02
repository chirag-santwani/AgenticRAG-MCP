"""
Test script to run the complete pipeline for Apple (AAPL) stock filings.

This script demonstrates the full workflow:
1. Download SEC filings for AAPL (10-K, 10-Q, 8-K)
2. Parse the filings and extract sections
3. Chunk the text using proposition-based chunking
4. Enrich chunks with metadata
5. Generate embeddings
6. Ingest into Redis via MCP server

Usage:
    python test_apple_pipeline.py
"""

import asyncio
import json
import logging
from pathlib import Path
from datetime import datetime

from backend.data_pipeline.downloader import SECDownloader
from backend.data_pipeline.parser import SECFilingParser
from backend.data_pipeline.chunker import TextChunker
from backend.data_pipeline.metadata_enricher import MetadataEnricher
from backend.data_pipeline.embedder import ChunkEmbedder
from backend.database.chunk_ingestion_mcp import MCPChunkIngestor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ApplePipeline:
    """Complete pipeline for processing Apple SEC filings."""

    def __init__(self, ticker: str = "AAPL"):
        """
        Initialize the pipeline for a specific ticker.

        Args:
            ticker: Stock ticker symbol (default: AAPL)
        """
        self.ticker = ticker
        self.data_dir = Path("data")
        self.filings_dir = self.data_dir / "filings"
        self.chunks_dir = self.data_dir / "chunks"

        # Create directories
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        # Initialize pipeline components
        self.downloader = SECDownloader()
        self.parser = SECFilingParser()
        self.chunker = TextChunker()
        self.enricher = MetadataEnricher()
        self.embedder = ChunkEmbedder()

        logger.info(f"Initialized pipeline for {ticker}")

    def step1_download_filings(self, filing_types: list = None) -> dict:
        """
        Step 1: Download SEC filings for Apple.

        Args:
            filing_types: List of filing types to download
                         Default: ['10-K', '10-Q', '8-K']

        Returns:
            Dictionary with download statistics
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 1: Downloading SEC Filings")
        logger.info(f"{'='*60}")

        if filing_types is None:
            filing_types = ['10-K', '10-Q', '8-K']

        results = {}

        for filing_type in filing_types:
            logger.info(f"\nDownloading {filing_type} filings for {self.ticker}...")

            if filing_type == '10-K':
                # Download last 2 annual reports
                count = self.downloader.download_filings(
                    ticker=self.ticker,
                    filing_type='10-K',
                    amount=2
                )
            elif filing_type == '10-Q':
                # Download last 8 quarterly reports
                count = self.downloader.download_filings(
                    ticker=self.ticker,
                    filing_type='10-Q',
                    amount=8
                )
            elif filing_type == '8-K':
                # Download last 6 months of 8-K filings
                count = self.downloader.download_filings(
                    ticker=self.ticker,
                    filing_type='8-K',
                    amount=20,
                    after_date="2024-04-01"
                )
            else:
                count = self.downloader.download_filings(
                    ticker=self.ticker,
                    filing_type=filing_type,
                    amount=5
                )

            results[filing_type] = count
            logger.info(f"✓ Downloaded {count} {filing_type} filings")

        logger.info(f"\n✓ Download complete: {sum(results.values())} total filings")
        return results

    def step2_parse_filings(self) -> list:
        """
        Step 2: Parse downloaded filings and extract sections.

        Returns:
            List of parsed sections with metadata
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 2: Parsing SEC Filings")
        logger.info(f"{'='*60}")

        # Find all downloaded filing files
        filing_path = self.filings_dir / "sec-edgar-filings" / self.ticker

        if not filing_path.exists():
            logger.error(f"No filings found at {filing_path}")
            return []

        all_sections = []
        filing_count = 0

        # Process each filing type
        for filing_type_dir in filing_path.iterdir():
            if not filing_type_dir.is_dir():
                continue

            filing_type = filing_type_dir.name
            logger.info(f"\nProcessing {filing_type} filings...")

            # Process each filing
            for filing_dir in filing_type_dir.iterdir():
                if not filing_dir.is_dir():
                    continue

                # Find the primary document (usually full-submission.txt)
                primary_doc = filing_dir / "full-submission.txt"
                if not primary_doc.exists():
                    # Try finding HTML files
                    html_files = list(filing_dir.glob("*.htm"))
                    if html_files:
                        primary_doc = html_files[0]
                    else:
                        logger.warning(f"No primary document found in {filing_dir}")
                        continue

                try:
                    # Parse the filing
                    sections = self.parser.parse_filing(
                        file_path=str(primary_doc),
                        filing_type=filing_type
                    )

                    # Add ticker metadata
                    for section in sections:
                        section['metadata']['ticker'] = self.ticker

                    all_sections.extend(sections)
                    filing_count += 1
                    logger.info(f"  ✓ Parsed {len(sections)} sections from {filing_dir.name}")

                except Exception as e:
                    logger.error(f"  ✗ Error parsing {primary_doc}: {e}")

        logger.info(f"\n✓ Parsed {filing_count} filings → {len(all_sections)} sections")
        return all_sections

    def step3_chunk_sections(self, sections: list) -> list:
        """
        Step 3: Chunk sections into smaller pieces.

        Args:
            sections: List of parsed sections

        Returns:
            List of chunks with metadata
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 3: Chunking Sections")
        logger.info(f"{'='*60}")

        all_chunks = []

        for section in sections:
            try:
                # Chunk the section
                chunks = self.chunker.chunk_text(
                    text=section['text'],
                    metadata=section['metadata']
                )
                all_chunks.extend(chunks)

            except Exception as e:
                logger.error(f"Error chunking section: {e}")

        logger.info(f"✓ Created {len(all_chunks)} chunks from {len(sections)} sections")
        return all_chunks

    def step4_enrich_chunks(self, chunks: list) -> list:
        """
        Step 4: Enrich chunks with metadata (propositions, summaries, tags).

        Args:
            chunks: List of chunks

        Returns:
            List of enriched chunks
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 4: Enriching Chunks with Metadata")
        logger.info(f"{'='*60}")

        enriched_chunks = self.enricher.enrich_chunks_batch(
            chunks=chunks,
            show_progress=True
        )

        logger.info(f"✓ Enriched {len(enriched_chunks)} chunks")
        return enriched_chunks

    def step5_generate_embeddings(self, chunks: list) -> list:
        """
        Step 5: Generate vector embeddings for chunks.

        Args:
            chunks: List of enriched chunks

        Returns:
            List of chunks with embeddings
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 5: Generating Embeddings")
        logger.info(f"{'='*60}")

        embedded_chunks = self.embedder.embed_chunks_batch(
            chunks=chunks,
            show_progress=True
        )

        # Save to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.chunks_dir / f"{self.ticker}_embedded_{timestamp}.jsonl"

        with open(output_file, 'w') as f:
            for chunk in embedded_chunks:
                f.write(json.dumps(chunk) + '\n')

        logger.info(f"✓ Generated embeddings for {len(embedded_chunks)} chunks")
        logger.info(f"✓ Saved to: {output_file}")

        return embedded_chunks, str(output_file)

    async def step6_ingest_to_redis(self, embedded_file: str):
        """
        Step 6: Ingest embedded chunks into Redis via MCP server.

        Args:
            embedded_file: Path to JSONL file with embedded chunks
        """
        logger.info(f"\n{'='*60}")
        logger.info("STEP 6: Ingesting to Redis via MCP Server")
        logger.info(f"{'='*60}")

        # Initialize MCP ingestor
        ingestor = MCPChunkIngestor(
            index_name="sec_filings_idx",
            vector_dim=3072,
            batch_size=10,
            mcp_server_path="../mcp-server"
        )

        try:
            # Initialize connection
            logger.info("Connecting to MCP server...")
            await ingestor.initialize()

            # Create index (drop existing if needed)
            logger.info("Creating Redis index...")
            success = await ingestor.create_index(drop_existing=True)

            if not success:
                logger.error("Failed to create index")
                return

            # Ingest chunks
            logger.info(f"Ingesting chunks from: {embedded_file}")
            stats = await ingestor.ingest_chunks_from_file(
                embedded_file,
                show_progress=True
            )

            # Display results
            logger.info(f"\n{'='*60}")
            logger.info("Ingestion Statistics:")
            logger.info(f"{'='*60}")
            logger.info(f"  Total chunks: {stats['total']}")
            logger.info(f"  Successfully ingested: {stats['ingested']}")
            logger.info(f"  Failed: {stats['failed']}")
            logger.info(f"  Success rate: {stats['ingested']/stats['total']*100:.1f}%")

            # Get index info
            logger.info("\nGetting index information...")
            await ingestor.get_index_info()

        except Exception as e:
            logger.error(f"Error during ingestion: {e}", exc_info=True)

        finally:
            # Close connection
            await ingestor.close()

    async def run_full_pipeline(self, skip_download: bool = False):
        """
        Run the complete pipeline from download to ingestion.

        Args:
            skip_download: If True, skip download step (use existing files)
        """
        logger.info(f"\n{'#'*60}")
        logger.info(f"# Apple (AAPL) SEC Filings - Complete Pipeline")
        logger.info(f"{'#'*60}\n")

        try:
            # Step 1: Download filings
            if not skip_download:
                download_stats = self.step1_download_filings()
            else:
                logger.info("Skipping download step (using existing files)")

            # Step 2: Parse filings
            sections = self.step2_parse_filings()
            if not sections:
                logger.error("No sections parsed. Aborting pipeline.")
                return

            # Step 3: Chunk sections
            chunks = self.step3_chunk_sections(sections)
            if not chunks:
                logger.error("No chunks created. Aborting pipeline.")
                return

            # Step 4: Enrich chunks
            enriched_chunks = self.step4_enrich_chunks(chunks)

            # Step 5: Generate embeddings
            embedded_chunks, embedded_file = self.step5_generate_embeddings(enriched_chunks)

            # Step 6: Ingest to Redis
            await self.step6_ingest_to_redis(embedded_file)

            logger.info(f"\n{'#'*60}")
            logger.info("# Pipeline Complete!")
            logger.info(f"{'#'*60}\n")

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)


async def main():
    """Main entry point."""
    # Create pipeline
    pipeline = ApplePipeline(ticker="AAPL")

    # Run full pipeline
    # Set skip_download=True if you want to reuse already downloaded files
    await pipeline.run_full_pipeline(skip_download=False)


if __name__ == "__main__":
    asyncio.run(main())
