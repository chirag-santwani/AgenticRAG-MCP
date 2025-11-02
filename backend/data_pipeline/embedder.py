"""
Chunk Embedder Module

This module generates vector embeddings for processed chunks using OpenAI's
text-embedding-3-large model and transforms them into the final schema for
storage in a vector database.

Key Features:
- Generate 3072-dimensional embeddings using text-embedding-3-large
- Transform chunks to final schema with chunk_id
- Extract filing dates from metadata
- Batch processing for API efficiency
- Progress tracking and error handling
- Cost estimation and reporting

Usage:
    from backend.data_pipeline.embedder import ChunkEmbedder

    embedder = ChunkEmbedder()
    embedded_chunks = embedder.embed_chunks_batch(chunks)
"""

import os
import hashlib
import logging
import re
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChunkEmbedder:
    """
    Generate embeddings for chunks and transform to final schema.

    Uses OpenAI's text-embedding-3-large model to create 3072-dimensional
    vectors optimized for semantic search and retrieval.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-large",
        batch_size: int = 100,
        max_retries: int = 3
    ):
        """
        Initialize the chunk embedder.

        Args:
            model: OpenAI embedding model to use (default: text-embedding-3-large)
            batch_size: Number of chunks to process in one API call
            max_retries: Maximum number of retries for failed API calls
        """
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries

        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        self.client = OpenAI(api_key=api_key)

        # Embedding dimensions for each model
        self.embedding_dims = {
            "text-embedding-3-large": 3072,
            "text-embedding-3-small": 1536,
            "text-embedding-ada-002": 1536
        }

        logger.info(f"Initialized ChunkEmbedder with model: {model}")
        logger.info(f"Embedding dimensions: {self.embedding_dims.get(model, 'unknown')}")

    def generate_chunk_id(
        self,
        ticker: str,
        filing_type: str,
        section: str,
        chunk_index: int,
        text_hash: Optional[str] = None
    ) -> str:
        """
        Generate a unique identifier for a chunk.

        Format: {ticker}_{filing_type}_{section}_{chunk_index}_{hash}
        Example: TSLA_10-K_risk_factors_0_a3f2b1

        Args:
            ticker: Stock ticker symbol
            filing_type: Type of SEC filing
            section: Section name
            chunk_index: Index of chunk within section
            text_hash: Optional hash of chunk text (first 6 chars)

        Returns:
            Unique chunk identifier
        """
        # Normalize components
        ticker = ticker.upper()
        filing_type = filing_type.replace("/", "-")
        section = section.lower().replace(" ", "_")

        # Create base ID
        chunk_id = f"{ticker}_{filing_type}_{section}_{chunk_index}"

        # Add hash if provided
        if text_hash:
            chunk_id += f"_{text_hash[:6]}"

        return chunk_id

    def extract_filing_date(self, metadata: Dict[str, Any]) -> Optional[str]:
        """
        Extract filing date from chunk metadata.

        Looks for filing_date in metadata or attempts to parse from
        file_path or other fields.

        Args:
            metadata: Chunk metadata dictionary

        Returns:
            Filing date in YYYY-MM-DD format or None
        """
        # Check for explicit filing_date field
        if "filing_date" in metadata:
            return metadata["filing_date"]

        # Try to extract from file_path
        file_path = metadata.get("file_path", "")
        if file_path:
            # SEC filings often have accession numbers like: 0001628280-24-002390
            # The format is: XXXXXXXXXX-YY-NNNNNN where YY is the year
            match = re.search(r'/(\d{10})-(\d{2})-(\d{6})/', file_path)
            if match:
                year = f"20{match.group(2)}"
                # Use January 1st as default since we don't have exact date
                return f"{year}-01-01"

        # Try to extract from accession_number
        accession = metadata.get("accession_number", "")
        if accession:
            match = re.search(r'(\d{10})-(\d{2})-(\d{6})', accession)
            if match:
                year = f"20{match.group(2)}"
                return f"{year}-01-01"

        return None

    def transform_to_schema(
        self,
        chunk: Dict[str, Any],
        embedding: List[float],
        chunk_index: int
    ) -> Dict[str, Any]:
        """
        Transform enriched chunk to final schema with embedding.

        Args:
            chunk: Enriched chunk dictionary
            embedding: Vector embedding (3072-dim)
            chunk_index: Global chunk index

        Returns:
            Chunk in final schema format
        """
        # Extract metadata
        metadata = chunk.get("metadata", {})
        enriched_metadata = chunk.get("enriched_metadata", {})

        # Generate chunk ID
        text_hash = hashlib.md5(chunk.get("text", "").encode()).hexdigest()
        chunk_id = self.generate_chunk_id(
            ticker=metadata.get("ticker", "UNKNOWN"),
            filing_type=metadata.get("filing_type", "UNKNOWN"),
            section=metadata.get("section", "unknown"),
            chunk_index=chunk_index,
            text_hash=text_hash
        )

        # Extract filing date
        filing_date = self.extract_filing_date(metadata)

        # Extract financial metrics from enriched metadata
        financial_entities = enriched_metadata.get("financial_entities", [])
        financial_metrics = []
        for entity in financial_entities:
            if isinstance(entity, dict):
                entity_type = entity.get("entity_type", "")
                if entity_type in ["monetary", "percentage", "ratio"]:
                    context = entity.get("context", "")
                    if context:
                        # Extract metric names from context
                        for keyword in ["revenue", "margin", "profit", "loss", "debt", "equity", "assets", "liabilities"]:
                            if keyword in context.lower():
                                financial_metrics.append(keyword)
        financial_metrics = list(set(financial_metrics))  # Remove duplicates

        # Extract temporal references
        temporal_entities = enriched_metadata.get("temporal_entities", [])
        temporal_refs = []
        for entity in temporal_entities:
            if isinstance(entity, dict):
                normalized = entity.get("normalized", "")
                if normalized:
                    temporal_refs.append(normalized)

        # Extract entities (companies mentioned)
        entities = enriched_metadata.get("companies_mentioned", [])
        if metadata.get("ticker"):
            entities.insert(0, metadata.get("ticker"))  # Add ticker at front

        # Build final schema
        final_chunk = {
            "chunk_id": chunk_id,
            "propositions": chunk.get("propositions", []),
            "chunk_summary": chunk.get("summary", ""),
            "metadata": {
                "ticker": metadata.get("ticker", ""),
                "filing_type": metadata.get("filing_type", ""),
                "filing_date": filing_date,
                "section": metadata.get("section", ""),
                "subsection": metadata.get("subsection"),  # May be None
                "financial_metrics": financial_metrics,
                "temporal_refs": temporal_refs,
                "entities": entities,
                "chunk_type": enriched_metadata.get("chunk_type", ""),
                "proposition_count": chunk.get("proposition_count", 0),
                # Additional useful fields
                "file_name": metadata.get("file_name"),
                "section_path": enriched_metadata.get("section_path"),
                "has_numerical_data": enriched_metadata.get("has_numerical_data", False),
                "is_forward_looking": enriched_metadata.get("is_forward_looking", False),
                "risk_score": enriched_metadata.get("risk_score", 0.0),
                "semantic_tags": enriched_metadata.get("semantic_tags", [])
            },
            "embedding": embedding,
            "search_text": chunk.get("search_text", chunk.get("text", "")),
            "text": chunk.get("text", ""),  # Keep original text for reference
            "token_count": chunk.get("token_count", 0)
        }

        return final_chunk

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector

        Raises:
            Exception: If API call fails after retries
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text,
                    encoding_format="float"
                )
                return response.data[0].embedding

            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.warning(f"Embedding generation failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                    continue
                else:
                    logger.error(f"Embedding generation failed after {self.max_retries} attempts: {e}")
                    raise

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in a single API call.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors

        Raises:
            Exception: If API call fails after retries
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts,
                    encoding_format="float"
                )

                # Sort by index to ensure correct order
                embeddings = sorted(response.data, key=lambda x: x.index)
                return [e.embedding for e in embeddings]

            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.warning(f"Batch embedding failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                    continue
                else:
                    logger.error(f"Batch embedding failed after {self.max_retries} attempts: {e}")
                    raise

    def embed_chunk(
        self,
        chunk: Dict[str, Any],
        chunk_index: int
    ) -> Dict[str, Any]:
        """
        Generate embedding for a single chunk and transform to final schema.

        Args:
            chunk: Enriched chunk dictionary
            chunk_index: Global chunk index

        Returns:
            Chunk with embedding in final schema
        """
        # Use search_text for embedding (optimized for retrieval)
        text_to_embed = chunk.get("search_text", chunk.get("text", ""))

        # Generate embedding
        embedding = self.generate_embedding(text_to_embed)

        # Transform to final schema
        final_chunk = self.transform_to_schema(chunk, embedding, chunk_index)

        return final_chunk

    def embed_chunks_batch(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for multiple chunks with batch processing.

        Args:
            chunks: List of enriched chunk dictionaries
            show_progress: Whether to show progress bar

        Returns:
            List of chunks with embeddings in final schema
        """
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        logger.info(f"Using model: {self.model}")
        logger.info(f"Batch size: {self.batch_size}")

        embedded_chunks = []

        # Process in batches
        for i in tqdm(
            range(0, len(chunks), self.batch_size),
            desc="Generating embeddings",
            disable=not show_progress
        ):
            batch = chunks[i:i + self.batch_size]

            # Extract texts to embed
            texts = [
                chunk.get("search_text", chunk.get("text", ""))
                for chunk in batch
            ]

            # Generate embeddings for batch
            embeddings = self.generate_embeddings_batch(texts)

            # Transform each chunk to final schema
            for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                chunk_index = i + j
                final_chunk = self.transform_to_schema(chunk, embedding, chunk_index)
                embedded_chunks.append(final_chunk)

        logger.info(f"✓ Generated embeddings for {len(embedded_chunks)} chunks")

        return embedded_chunks

    def estimate_cost(self, num_chunks: int, avg_tokens_per_chunk: int = 200) -> Dict[str, float]:
        """
        Estimate API cost for embedding generation.

        Pricing (as of 2024):
        - text-embedding-3-large: $0.13 per 1M tokens
        - text-embedding-3-small: $0.02 per 1M tokens

        Args:
            num_chunks: Number of chunks to embed
            avg_tokens_per_chunk: Average tokens per chunk

        Returns:
            Dictionary with cost estimates
        """
        total_tokens = num_chunks * avg_tokens_per_chunk

        # Pricing per 1M tokens
        pricing = {
            "text-embedding-3-large": 0.13,
            "text-embedding-3-small": 0.02,
            "text-embedding-ada-002": 0.10
        }

        cost_per_1m = pricing.get(self.model, 0.13)
        total_cost = (total_tokens / 1_000_000) * cost_per_1m

        return {
            "num_chunks": num_chunks,
            "total_tokens": total_tokens,
            "cost_per_1m_tokens": cost_per_1m,
            "estimated_cost_usd": round(total_cost, 4),
            "model": self.model
        }

    def get_embedding_stats(self, embedded_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about embedded chunks.

        Args:
            embedded_chunks: List of chunks with embeddings

        Returns:
            Dictionary with statistics
        """
        if not embedded_chunks:
            return {}

        # Count chunks by filing type
        chunks_by_filing_type = {}
        for chunk in embedded_chunks:
            filing_type = chunk.get("metadata", {}).get("filing_type", "unknown")
            chunks_by_filing_type[filing_type] = chunks_by_filing_type.get(filing_type, 0) + 1

        # Count chunks by type
        chunks_by_type = {}
        for chunk in embedded_chunks:
            chunk_type = chunk.get("metadata", {}).get("chunk_type", "unknown")
            chunks_by_type[chunk_type] = chunks_by_type.get(chunk_type, 0) + 1

        # Count chunks with embeddings
        chunks_with_embeddings = sum(
            1 for chunk in embedded_chunks
            if chunk.get("embedding") and len(chunk.get("embedding", [])) > 0
        )

        # Get embedding dimensions
        first_embedding = next(
            (chunk.get("embedding") for chunk in embedded_chunks if chunk.get("embedding")),
            []
        )
        embedding_dim = len(first_embedding)

        return {
            "total_chunks": len(embedded_chunks),
            "chunks_with_embeddings": chunks_with_embeddings,
            "embedding_dimension": embedding_dim,
            "chunks_by_filing_type": chunks_by_filing_type,
            "chunks_by_type": chunks_by_type,
            "model_used": self.model
        }


def main():
    """Example usage of ChunkEmbedder."""
    import json
    from pathlib import Path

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

    # Ask for confirmation
    response = input("\nProceed with embedding generation? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return

    # Generate embeddings
    print("\nGenerating embeddings...")
    embedded_chunks = embedder.embed_chunks_batch(chunks, show_progress=True)

    # Get statistics
    stats = embedder.get_embedding_stats(embedded_chunks)
    print(f"\n✓ Embedding Statistics:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Chunks with embeddings: {stats['chunks_with_embeddings']}")
    print(f"  Embedding dimension: {stats['embedding_dimension']}")
    print(f"  Model: {stats['model_used']}")

    # Save embedded chunks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ticker = chunks[0].get("metadata", {}).get("ticker", "UNKNOWN")
    output_file = chunks_dir / f"{ticker}_embedded_{timestamp}.jsonl"

    print(f"\nSaving to: {output_file}")
    with open(output_file, "w") as f:
        for chunk in embedded_chunks:
            json.dump(chunk, f, ensure_ascii=False)
            f.write("\n")

    # Save statistics
    stats_file = chunks_dir / f"{ticker}_embedding_stats_{timestamp}.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"✓ Saved {len(embedded_chunks)} embedded chunks")
    print(f"✓ Saved statistics to: {stats_file}")


if __name__ == "__main__":
    main()
