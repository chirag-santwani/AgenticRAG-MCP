"""
Complete SEC Filing Processing Pipeline

This script runs the full pipeline:
1. Download SEC filings using downloader
2. Parse filings to extract text, tables, sections
3. Chunk with AgenticChunker (proposition-based)
4. Enrich metadata (financial entities, temporal data, semantic tags)
5. Save raw filings and processed chunks

Usage:
    python process_sec_filings.py --ticker NVDA
    python process_sec_filings.py --ticker NVDA --summaries
    python process_sec_filings.py --ticker NVDA --filing-types 10-K 10-Q
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

from backend.data_pipeline.downloader import SECDownloader
from backend.data_pipeline.parser import SECFilingParser
from backend.data_pipeline.chunker import AgenticChunker
from backend.data_pipeline.metadata_enricher import ChunkMetadataEnricher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SECFilingPipeline:
    """Complete pipeline for processing SEC filings."""

    def __init__(
        self,
        ticker: str,
        filings_dir: Path = Path("data/filings"),
        chunks_dir: Path = Path("data/chunks"),
    ):
        """
        Initialize the SEC filing pipeline.

        Args:
            ticker: Stock ticker symbol (e.g., 'NVDA')
            filings_dir: Directory to store raw filings
            chunks_dir: Directory to store processed chunks
        """
        self.ticker = ticker.upper()
        self.filings_dir = filings_dir
        self.chunks_dir = chunks_dir

        # Create directories
        self.filings_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.downloader = SECDownloader(download_folder=str(filings_dir))
        self.parser = SECFilingParser()
        self.chunker = AgenticChunker(max_chunk_size=1000, min_chunk_size=200)
        self.enricher = ChunkMetadataEnricher()

        logger.info(f"Initialized pipeline for {self.ticker}")
        logger.info(f"Filings directory: {self.filings_dir.absolute()}")
        logger.info(f"Chunks directory: {self.chunks_dir.absolute()}")

    def step1_download_filings(
        self,
        filing_types: List[str] = None
    ) -> Dict[str, int]:
        """
        Step 1: Download SEC filings.

        Args:
            filing_types: List of filing types to download (default: all)

        Returns:
            Dictionary with download counts
        """
        logger.info("=" * 70)
        logger.info("STEP 1: DOWNLOADING SEC FILINGS")
        logger.info("=" * 70)

        if filing_types is None:
            filing_types = ["10-K", "10-Q", "8-K"]

        logger.info(f"Downloading {', '.join(filing_types)} for {self.ticker}")

        results = self.downloader.download_all_required_filings(self.ticker)

        logger.info(f"✓ Download complete")
        for filing_type, count in results.items():
            logger.info(f"  {filing_type}: {count} filings")

        return results

    def step2_parse_filings(
        self,
        filing_types: List[str] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Step 2: Parse downloaded filings.

        Args:
            filing_types: List of filing types to parse

        Returns:
            Dictionary mapping filing type to parsed documents
        """
        logger.info("\n" + "=" * 70)
        logger.info("STEP 2: PARSING SEC FILINGS")
        logger.info("=" * 70)

        if filing_types is None:
            filing_types = ["10-K", "10-Q", "8-K"]

        all_parsed = {}

        for filing_type in filing_types:
            logger.info(f"\nParsing {filing_type} filings...")
            docs = self.parser.parse_filing_batch(self.ticker, filing_type)

            if docs:
                all_parsed[filing_type] = docs
                logger.info(f"✓ Parsed {len(docs)} {filing_type} document(s)")

                # Show sample document info
                doc = docs[0]
                logger.info(f"  Sample document:")
                logger.info(f"    File: {doc.get('file_name')}")
                logger.info(f"    Text length: {len(doc.get('full_text', ''))} chars")
                logger.info(f"    Tables: {doc.get('table_count', 0)}")
                logger.info(f"    Sections: {doc.get('section_count', 0)}")
            else:
                logger.warning(f"  No {filing_type} documents found")

        total_docs = sum(len(docs) for docs in all_parsed.values())
        logger.info(f"\n✓ Total documents parsed: {total_docs}")

        return all_parsed

    def step3_chunk_documents(
        self,
        parsed_docs: Dict[str, List[Dict[str, Any]]],
        generate_summaries: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Step 3: Chunk parsed documents using AgenticChunker.

        Args:
            parsed_docs: Dictionary of parsed documents by filing type
            generate_summaries: Whether to generate AI summaries

        Returns:
            List of all chunks
        """
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: CHUNKING DOCUMENTS")
        logger.info("=" * 70)
        logger.info(f"Generate AI summaries: {generate_summaries}")

        all_chunks = []

        for filing_type, docs in parsed_docs.items():
            logger.info(f"\nProcessing {filing_type} documents...")

            chunks = self.parser.chunk_parsed_documents(
                parsed_docs=docs,
                chunker=self.chunker,
                use_sections=True,
                generate_summaries=generate_summaries
            )

            all_chunks.extend(chunks)
            logger.info(f"✓ Created {len(chunks)} chunks from {filing_type}")

        logger.info(f"\n✓ Total chunks created: {len(all_chunks)}")

        # Statistics
        if all_chunks:
            total_propositions = sum(c.get("proposition_count", 0) for c in all_chunks)
            total_tokens = sum(c.get("token_count", 0) for c in all_chunks)
            avg_props = total_propositions / len(all_chunks)
            avg_tokens = total_tokens / len(all_chunks)

            logger.info(f"  Total propositions: {total_propositions}")
            logger.info(f"  Total tokens: {total_tokens}")
            logger.info(f"  Avg propositions/chunk: {avg_props:.1f}")
            logger.info(f"  Avg tokens/chunk: {avg_tokens:.1f}")

        return all_chunks

    def step4_enrich_metadata(
        self,
        chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Step 4: Enrich chunks with metadata.

        Args:
            chunks: List of chunks to enrich

        Returns:
            List of enriched chunks
        """
        logger.info("\n" + "=" * 70)
        logger.info("STEP 4: ENRICHING CHUNK METADATA")
        logger.info("=" * 70)

        enriched_chunks = self.enricher.enrich_chunks_batch(
            chunks,
            show_progress=True
        )

        logger.info(f"✓ Enriched {len(enriched_chunks)} chunks")

        # Statistics
        if enriched_chunks:
            chunks_with_fin_data = sum(
                1 for c in enriched_chunks
                if c.get("enriched_metadata", {}).get("has_numerical_data", False)
            )
            chunks_with_temporal = sum(
                1 for c in enriched_chunks
                if c.get("enriched_metadata", {}).get("has_temporal_data", False)
            )
            chunks_forward_looking = sum(
                1 for c in enriched_chunks
                if c.get("enriched_metadata", {}).get("is_forward_looking", False)
            )

            logger.info(f"  Chunks with financial data: {chunks_with_fin_data}")
            logger.info(f"  Chunks with temporal data: {chunks_with_temporal}")
            logger.info(f"  Forward-looking chunks: {chunks_forward_looking}")

            # Count by chunk type
            chunk_types = {}
            for c in enriched_chunks:
                chunk_type = c.get("enriched_metadata", {}).get("chunk_type", "unknown")
                chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1

            logger.info(f"\n  Chunks by type:")
            for chunk_type, count in sorted(chunk_types.items()):
                logger.info(f"    {chunk_type}: {count}")

        return enriched_chunks

    def step5_save_chunks(
        self,
        chunks: List[Dict[str, Any]],
        format: str = "jsonl"
    ) -> Path:
        """
        Step 5: Save processed chunks to disk.

        Args:
            chunks: List of enriched chunks
            format: Output format ('json' or 'jsonl')

        Returns:
            Path to saved file
        """
        logger.info("\n" + "=" * 70)
        logger.info("STEP 5: SAVING PROCESSED CHUNKS")
        logger.info("=" * 70)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.ticker}_chunks_{timestamp}.{format}"
        output_path = self.chunks_dir / filename

        logger.info(f"Saving to: {output_path.absolute()}")

        # Prepare chunks for serialization
        serializable_chunks = []
        for chunk in chunks:
            chunk_copy = chunk.copy()

            # Ensure metadata is serializable
            if "metadata" in chunk_copy:
                chunk_copy["metadata"] = {
                    k: str(v) if not isinstance(v, (str, int, float, bool, list, dict, type(None)))
                    else v
                    for k, v in chunk_copy["metadata"].items()
                }

            serializable_chunks.append(chunk_copy)

        # Save based on format
        if format == "jsonl":
            # Save as JSON Lines (one JSON object per line)
            with open(output_path, "w", encoding="utf-8") as f:
                for chunk in serializable_chunks:
                    json.dump(chunk, f, ensure_ascii=False)
                    f.write("\n")
        else:
            # Save as single JSON array
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(serializable_chunks, f, indent=2, ensure_ascii=False)

        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"✓ Saved {len(chunks)} chunks")
        logger.info(f"  File size: {file_size_mb:.2f} MB")
        logger.info(f"  Format: {format}")

        # Also save a summary file
        summary_path = self.chunks_dir / f"{self.ticker}_summary_{timestamp}.json"
        summary = self._create_summary(chunks)

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"✓ Saved summary to: {summary_path.name}")

        return output_path

    def _create_summary(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create a summary of the processed chunks."""
        summary = {
            "ticker": self.ticker,
            "timestamp": datetime.now().isoformat(),
            "total_chunks": len(chunks),
            "total_propositions": sum(c.get("proposition_count", 0) for c in chunks),
            "total_tokens": sum(c.get("token_count", 0) for c in chunks),
        }

        # Filing types
        filing_types = {}
        for chunk in chunks:
            filing_type = chunk.get("metadata", {}).get("filing_type", "unknown")
            filing_types[filing_type] = filing_types.get(filing_type, 0) + 1
        summary["chunks_by_filing_type"] = filing_types

        # Sections
        sections = {}
        for chunk in chunks:
            section = chunk.get("metadata", {}).get("section", "unknown")
            sections[section] = sections.get(section, 0) + 1
        summary["chunks_by_section"] = sections

        # Enrichment stats
        if chunks and "enriched_metadata" in chunks[0]:
            summary["enrichment_stats"] = {
                "chunks_with_financial_data": sum(
                    1 for c in chunks
                    if c.get("enriched_metadata", {}).get("has_numerical_data", False)
                ),
                "chunks_with_temporal_data": sum(
                    1 for c in chunks
                    if c.get("enriched_metadata", {}).get("has_temporal_data", False)
                ),
                "forward_looking_chunks": sum(
                    1 for c in chunks
                    if c.get("enriched_metadata", {}).get("is_forward_looking", False)
                ),
            }

            # Chunk types
            chunk_types = {}
            for c in chunks:
                chunk_type = c.get("enriched_metadata", {}).get("chunk_type", "unknown")
                chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
            summary["chunks_by_type"] = chunk_types

            # Semantic tags distribution
            all_tags = []
            for c in chunks:
                all_tags.extend(c.get("enriched_metadata", {}).get("semantic_tags", []))
            tag_counts = {}
            for tag in all_tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            summary["top_semantic_tags"] = dict(
                sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            )

        return summary

    def run_complete_pipeline(
        self,
        filing_types: List[str] = None,
        generate_summaries: bool = False,
        output_format: str = "jsonl"
    ) -> Path:
        """
        Run the complete pipeline from download to save.

        Args:
            filing_types: List of filing types to process
            generate_summaries: Whether to generate AI summaries
            output_format: Output format for chunks

        Returns:
            Path to saved chunks file
        """
        logger.info("\n" + "=" * 70)
        logger.info(f"SEC FILING PROCESSING PIPELINE - {self.ticker}")
        logger.info("=" * 70)
        logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        start_time = datetime.now()

        try:
            # Step 1: Download
            download_results = self.step1_download_filings(filing_types)

            # Step 2: Parse
            parsed_docs = self.step2_parse_filings(filing_types)

            # Step 3: Chunk
            chunks = self.step3_chunk_documents(parsed_docs, generate_summaries)

            # Step 4: Enrich
            enriched_chunks = self.step4_enrich_metadata(chunks)

            # Step 5: Save
            output_path = self.step5_save_chunks(enriched_chunks, output_format)

            # Final summary
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            logger.info("\n" + "=" * 70)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 70)
            logger.info(f"Duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
            logger.info(f"Output: {output_path.absolute()}")
            logger.info(f"Chunks created: {len(enriched_chunks)}")

            return output_path

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise


def main():
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser(
        description="Process SEC filings: download, parse, chunk, and enrich metadata"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="Stock ticker symbol (e.g., NVDA, TSLA, AAPL)"
    )
    parser.add_argument(
        "--filing-types",
        nargs="+",
        default=["10-K", "10-Q", "8-K"],
        help="Filing types to process (default: 10-K 10-Q 8-K)"
    )
    parser.add_argument(
        "--summaries",
        action="store_true",
        help="Generate AI summaries for chunks (slower, costs API credits)"
    )
    parser.add_argument(
        "--format",
        choices=["json", "jsonl"],
        default="jsonl",
        help="Output format for chunks (default: jsonl)"
    )
    parser.add_argument(
        "--filings-dir",
        type=Path,
        default=Path("data/filings"),
        help="Directory for raw filings (default: data/filings)"
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=Path("data/chunks"),
        help="Directory for processed chunks (default: data/chunks)"
    )

    args = parser.parse_args()

    # Create and run pipeline
    pipeline = SECFilingPipeline(
        ticker=args.ticker,
        filings_dir=args.filings_dir,
        chunks_dir=args.chunks_dir
    )

    output_path = pipeline.run_complete_pipeline(
        filing_types=args.filing_types,
        generate_summaries=args.summaries,
        output_format=args.format
    )

    print(f"\n{'='*70}")
    print("✓ Pipeline completed successfully!")
    print(f"✓ Chunks saved to: {output_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
