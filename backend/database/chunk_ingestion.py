"""
Chunk Ingestion Module for Redis Vector Store

This module handles ingestion of embedded chunks into Redis using the MCP server.
It creates an optimized index schema and stores chunks with all metadata for
efficient semantic search and filtering.

Key Features:
- Create Redis vector search index with comprehensive schema
- Ingest embedded chunks with 3072-dim vectors
- Store all metadata fields for filtering
- Batch processing for performance
- Progress tracking and error handling
- Index management (create, delete, rebuild)

Usage:
    from backend.database.chunk_ingestion import ChunkIngestor

    ingestor = ChunkIngestor()
    ingestor.create_index()
    ingestor.ingest_chunks_from_file("data/chunks/TSLA_embedded_20251023.jsonl")
"""

import json
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm

from redis.commands.search.field import (
    VectorField,
    TextField,
    NumericField,
    TagField
)
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from backend.database.redis_client import redis_client

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChunkIngestor:
    """
    Ingest embedded chunks into Redis vector store.

    Creates a comprehensive index schema with vector embeddings and metadata
    for efficient semantic search with filtering capabilities.
    """

    def __init__(
        self,
        index_name: str = "sec_filings_idx",
        vector_dim: int = 3072,
        batch_size: int = 100
    ):
        """
        Initialize the chunk ingestor.

        Args:
            index_name: Name of the Redis search index
            vector_dim: Dimension of embedding vectors (default: 3072 for text-embedding-3-large)
            batch_size: Number of chunks to process in one batch
        """
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.batch_size = batch_size
        self.client = redis_client.get_client()

        logger.info(f"Initialized ChunkIngestor with index: {index_name}")
        logger.info(f"Vector dimension: {vector_dim}")

    def create_index(
        self,
        distance_metric: str = "COSINE",
        drop_existing: bool = False
    ) -> bool:
        """
        Create Redis vector search index with comprehensive schema.

        Schema includes:
        - Vector field for embeddings (3072-dim)
        - Text fields for searchable content
        - Tag fields for categorical filtering
        - Numeric fields for numerical filtering

        Args:
            distance_metric: Vector similarity metric (COSINE, L2, IP)
            drop_existing: Whether to drop existing index

        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if index exists
            try:
                self.client.ft(self.index_name).info()
                if drop_existing:
                    logger.info(f"Dropping existing index: {self.index_name}")
                    self.delete_index()
                else:
                    logger.info(f"Index {self.index_name} already exists")
                    return True
            except Exception:
                pass

            logger.info(f"Creating index: {self.index_name}")

            # Define comprehensive schema
            schema = (
                # Vector embedding field
                VectorField(
                    "embedding",
                    "HNSW",  # Hierarchical Navigable Small World algorithm
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.vector_dim,
                        "DISTANCE_METRIC": distance_metric,
                        "INITIAL_CAP": 200,  # Reduced for Redis Cloud free tier
                        "M": 16,  # Number of connections per node
                        "EF_CONSTRUCTION": 200  # Size of dynamic candidate list
                    },
                ),

                # Text fields (searchable)
                TextField("text", weight=1.0),
                TextField("search_text", weight=2.0),  # Higher weight for search-optimized text
                TextField("chunk_summary"),

                # Tag fields (exact match filtering)
                TagField("chunk_id"),
                TagField("ticker"),
                TagField("filing_type"),
                TagField("section"),
                TagField("chunk_type"),
                TagField("semantic_tags", separator="|"),
                TagField("entities", separator="|"),
                TagField("financial_metrics", separator="|"),
                TagField("temporal_refs", separator="|"),

                # Text fields for partial matching
                TextField("filing_date"),
                TextField("section_path"),
                TextField("file_name"),

                # Numeric fields
                NumericField("proposition_count"),
                NumericField("token_count"),
                NumericField("risk_score"),

                # Boolean fields (stored as numeric: 0/1)
                NumericField("has_numerical_data"),
                NumericField("is_forward_looking"),
            )

            # Create index with prefix for chunk documents
            self.client.ft(self.index_name).create_index(
                fields=schema,
                definition=IndexDefinition(
                    prefix=["chunk:"],
                    index_type=IndexType.HASH
                ),
            )

            logger.info(f"✓ Index {self.index_name} created successfully")
            logger.info(f"  Vector dimension: {self.vector_dim}")
            logger.info(f"  Distance metric: {distance_metric}")
            return True

        except Exception as e:
            logger.error(f"Error creating index: {e}", exc_info=True)
            return False

    def prepare_chunk_for_redis(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare chunk for Redis storage.

        Converts embedding to bytes and formats metadata fields.

        Args:
            chunk: Embedded chunk dictionary

        Returns:
            Dictionary ready for Redis HSET
        """
        metadata = chunk.get("metadata", {})

        # Convert embedding to bytes
        embedding_bytes = np.array(chunk["embedding"], dtype=np.float32).tobytes()

        # Prepare Redis document
        redis_doc = {
            # Vector embedding
            "embedding": embedding_bytes,

            # Core fields
            "chunk_id": chunk["chunk_id"],
            "text": chunk.get("text", ""),
            "search_text": chunk.get("search_text", ""),
            "chunk_summary": chunk.get("chunk_summary", ""),

            # Metadata - categorical
            "ticker": metadata.get("ticker", ""),
            "filing_type": metadata.get("filing_type", ""),
            "filing_date": metadata.get("filing_date", ""),
            "section": metadata.get("section", ""),
            "chunk_type": metadata.get("chunk_type", ""),
            "file_name": metadata.get("file_name", ""),
            "section_path": metadata.get("section_path", ""),

            # Metadata - arrays (stored as pipe-separated tags)
            "semantic_tags": "|".join(metadata.get("semantic_tags", [])),
            "entities": "|".join(metadata.get("entities", [])),
            "financial_metrics": "|".join(metadata.get("financial_metrics", [])),
            "temporal_refs": "|".join(metadata.get("temporal_refs", [])),

            # Metadata - numeric
            "proposition_count": metadata.get("proposition_count", 0),
            "token_count": chunk.get("token_count", 0),
            "risk_score": metadata.get("risk_score", 0.0),

            # Metadata - boolean (as 0/1)
            "has_numerical_data": 1 if metadata.get("has_numerical_data") else 0,
            "is_forward_looking": 1 if metadata.get("is_forward_looking") else 0,
        }

        # Store propositions as JSON string
        if chunk.get("propositions"):
            redis_doc["propositions"] = json.dumps(chunk["propositions"])

        return redis_doc

    def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        Ingest embedded chunks into Redis.

        Args:
            chunks: List of embedded chunk dictionaries
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"Ingesting {len(chunks)} chunks into Redis")

        total_ingested = 0
        total_failed = 0

        # Process in batches
        for i in tqdm(
            range(0, len(chunks), self.batch_size),
            desc="Ingesting chunks",
            disable=not show_progress
        ):
            batch = chunks[i:i + self.batch_size]

            try:
                # Use pipeline for batch operations
                pipeline = self.client.pipeline()

                for chunk in batch:
                    # Generate Redis key
                    redis_key = f"chunk:{chunk['chunk_id']}"

                    # Prepare chunk data
                    redis_doc = self.prepare_chunk_for_redis(chunk)

                    # Add to pipeline
                    pipeline.hset(redis_key, mapping=redis_doc)

                # Execute pipeline
                pipeline.execute()
                total_ingested += len(batch)

            except Exception as e:
                logger.error(f"Error ingesting batch {i//self.batch_size}: {e}")
                total_failed += len(batch)

        logger.info(f"✓ Ingestion complete")
        logger.info(f"  Total ingested: {total_ingested}")
        logger.info(f"  Total failed: {total_failed}")

        return {
            "total": len(chunks),
            "ingested": total_ingested,
            "failed": total_failed
        }

    def ingest_chunks_from_file(
        self,
        file_path: str,
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        Load and ingest chunks from JSONL file.

        Args:
            file_path: Path to embedded chunks JSONL file
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"Loading chunks from: {file_path}")

        chunks = []
        with open(file_path, "r") as f:
            for line in f:
                chunk = json.loads(line)
                chunks.append(chunk)

        logger.info(f"Loaded {len(chunks)} chunks")

        return self.ingest_chunks(chunks, show_progress=show_progress)

    def search_chunks(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using vector similarity.

        Args:
            query_embedding: Query vector (3072-dim)
            top_k: Number of results to return
            filters: Optional filters (e.g., {"ticker": "TSLA", "filing_type": "10-K"})

        Returns:
            List of matching chunks with scores
        """
        try:
            # Convert query embedding to bytes
            query_bytes = np.array(query_embedding, dtype=np.float32).tobytes()

            # Build filter query
            filter_query = "*"
            if filters:
                filter_parts = []
                for key, value in filters.items():
                    if isinstance(value, list):
                        # For tag fields with multiple values
                        value_str = "|".join([f"\\{v}" if "-" in v else v for v in value])
                        filter_parts.append(f"@{key}:{{{value_str}}}")
                    else:
                        # Escape hyphens in tag values
                        escaped_value = value.replace("-", "\\-")
                        filter_parts.append(f"@{key}:{{{escaped_value}}}")
                if filter_parts:
                    filter_query = "(" + " ".join(filter_parts) + ")"

            # Build KNN query
            query_str = f"{filter_query}=>[KNN {top_k} @embedding $vector AS score]"

            query = (
                Query(query_str)
                .return_fields(
                    "chunk_id", "text", "ticker", "filing_type", "section",
                    "chunk_type", "proposition_count", "semantic_tags", "score"
                )
                .sort_by("score")
                .dialect(2)
            )

            # Execute search
            results = self.client.ft(self.index_name).search(
                query, query_params={"vector": query_bytes}
            )

            # Format results
            formatted_results = []
            for doc in results.docs:
                formatted_results.append({
                    "chunk_id": doc.chunk_id,
                    "text": doc.text,
                    "ticker": doc.ticker,
                    "filing_type": doc.filing_type,
                    "section": doc.section,
                    "chunk_type": doc.chunk_type,
                    "proposition_count": int(doc.proposition_count),
                    "semantic_tags": doc.semantic_tags.split("|") if doc.semantic_tags else [],
                    "score": float(doc.score)
                })

            return formatted_results

        except Exception as e:
            logger.error(f"Error searching chunks: {e}", exc_info=True)
            return []

    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific chunk by ID.

        Args:
            chunk_id: Chunk identifier

        Returns:
            Chunk dictionary or None if not found
        """
        try:
            redis_key = f"chunk:{chunk_id}"
            chunk_data = self.client.hgetall(redis_key)

            if not chunk_data:
                return None

            # Convert back from Redis format
            chunk = {
                "chunk_id": chunk_data.get("chunk_id"),
                "text": chunk_data.get("text"),
                "search_text": chunk_data.get("search_text"),
                "chunk_summary": chunk_data.get("chunk_summary"),
                "metadata": {
                    "ticker": chunk_data.get("ticker"),
                    "filing_type": chunk_data.get("filing_type"),
                    "filing_date": chunk_data.get("filing_date"),
                    "section": chunk_data.get("section"),
                    "chunk_type": chunk_data.get("chunk_type"),
                    "semantic_tags": chunk_data.get("semantic_tags", "").split("|"),
                    "entities": chunk_data.get("entities", "").split("|"),
                    "financial_metrics": chunk_data.get("financial_metrics", "").split("|"),
                    "temporal_refs": chunk_data.get("temporal_refs", "").split("|"),
                    "proposition_count": int(chunk_data.get("proposition_count", 0)),
                    "risk_score": float(chunk_data.get("risk_score", 0.0)),
                    "has_numerical_data": bool(int(chunk_data.get("has_numerical_data", 0))),
                    "is_forward_looking": bool(int(chunk_data.get("is_forward_looking", 0))),
                }
            }

            # Parse propositions if present
            if "propositions" in chunk_data:
                chunk["propositions"] = json.loads(chunk_data["propositions"])

            return chunk

        except Exception as e:
            logger.error(f"Error retrieving chunk {chunk_id}: {e}")
            return None

    def get_index_info(self) -> Dict[str, Any]:
        """
        Get information about the Redis index.

        Returns:
            Dictionary with index statistics
        """
        try:
            info = self.client.ft(self.index_name).info()

            # Extract key information
            stats = {
                "index_name": info.get("index_name"),
                "num_docs": info.get("num_docs"),
                "num_terms": info.get("num_terms"),
                "num_records": info.get("num_records"),
                "inverted_sz_mb": info.get("inverted_sz_mb"),
                "vector_index_sz_mb": info.get("vector_index_sz_mb"),
            }

            return stats

        except Exception as e:
            logger.error(f"Error getting index info: {e}")
            return {}

    def delete_index(self, delete_documents: bool = True) -> bool:
        """
        Delete the Redis search index.

        Args:
            delete_documents: Whether to delete documents as well

        Returns:
            True if successful
        """
        try:
            self.client.ft(self.index_name).dropindex(delete_documents=delete_documents)
            logger.info(f"✓ Deleted index: {self.index_name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting index: {e}")
            return False

    def count_chunks(self, filters: Optional[Dict[str, str]] = None) -> int:
        """
        Count chunks matching filters.

        Args:
            filters: Optional filters

        Returns:
            Number of matching chunks
        """
        try:
            filter_query = "*"
            if filters:
                filter_parts = []
                for key, value in filters.items():
                    filter_parts.append(f"@{key}:{{{value}}}")
                if filter_parts:
                    filter_query = "(" + " ".join(filter_parts) + ")"

            query = Query(filter_query).no_content().dialect(2)
            results = self.client.ft(self.index_name).search(query)
            return results.total

        except Exception as e:
            logger.error(f"Error counting chunks: {e}")
            return 0


def main():
    """Example usage of ChunkIngestor."""
    import sys

    # Initialize ingestor
    ingestor = ChunkIngestor(
        index_name="sec_filings_idx",
        vector_dim=3072,
        batch_size=100
    )

    # Test Redis connection
    if not redis_client.ping():
        logger.error("Cannot connect to Redis. Make sure MCP server is running.")
        sys.exit(1)

    logger.info("✓ Connected to Redis")

    # Create index
    logger.info("\nCreating index...")
    if not ingestor.create_index(drop_existing=True):
        logger.error("Failed to create index")
        sys.exit(1)

    # Find all embedded chunks files
    chunks_dir = Path("data/chunks")
    embedded_files = sorted(chunks_dir.glob("*_embedded_*.jsonl"))

    if not embedded_files:
        logger.error("No embedded chunk files found in data/chunks/")
        sys.exit(1)

    logger.info(f"\nFound {len(embedded_files)} embedded files to ingest")

    # Ingest all files
    total_stats = {"total": 0, "ingested": 0, "failed": 0}

    for i, embedded_file in enumerate(embedded_files, 1):
        logger.info(f"\n[{i}/{len(embedded_files)}] Ingesting: {embedded_file.name}")
        stats = ingestor.ingest_chunks_from_file(str(embedded_file))

        total_stats["total"] += stats["total"]
        total_stats["ingested"] += stats["ingested"]
        total_stats["failed"] += stats["failed"]

        logger.info(f"  ✓ {stats['ingested']}/{stats['total']} chunks ingested")

    logger.info(f"\n✓ Overall Ingestion Statistics:")
    logger.info(f"  Total chunks: {total_stats['total']}")
    logger.info(f"  Ingested: {total_stats['ingested']}")
    logger.info(f"  Failed: {total_stats['failed']}")
    if total_stats['total'] > 0:
        logger.info(f"  Success rate: {total_stats['ingested']/total_stats['total']*100:.1f}%")

    # Get index info
    logger.info("\nIndex Information:")
    info = ingestor.get_index_info()
    for key, value in info.items():
        logger.info(f"  {key}: {value}")

    # Count chunks by ticker
    logger.info("\nChunk counts:")
    total = ingestor.count_chunks()
    logger.info(f"  Total: {total}")


if __name__ == "__main__":
    main()
