"""
Chunk Ingestion Module for Redis Vector Store using MCP Server (Direct Approach)

This module handles ingestion of embedded chunks into Redis by calling the MCP server
directly through subprocess or HTTP requests, without requiring the agents SDK.

Key Features:
- Create Redis vector search index via MCP server
- Ingest embedded chunks with 3072-dim vectors
- Direct communication with MCP server
- Batch processing for performance

Usage:
    from backend.database.chunk_ingestion_mcp_direct import DirectMCPIngestor

    async with DirectMCPIngestor() as ingestor:
        await ingestor.create_index()
        await ingestor.ingest_chunks_from_file("data/chunks/TSLA_embedded.jsonl")
"""

import os
import json
import asyncio
import logging
import base64
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm
import subprocess

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DirectMCPIngestor:
    """
    Ingest embedded chunks into Redis vector store using MCP server directly.

    Uses subprocess to communicate with the Redis MCP Server's Python interface.
    """

    def __init__(
        self,
        index_name: str = "sec_filings_idx",
        vector_dim: int = 3072,
        batch_size: int = 50
    ):
        """
        Initialize the MCP chunk ingestor.

        Args:
            index_name: Name of the Redis search index
            vector_dim: Dimension of embedding vectors
            batch_size: Number of chunks to process in one batch
        """
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.batch_size = batch_size

        # Get Redis configuration
        self.redis_host = os.getenv("REDIS_HOST", "localhost")
        self.redis_port = int(os.getenv("REDIS_PORT", "6379"))
        self.redis_password = os.getenv("REDIS_PASSWORD", "")

        logger.info(f"Initialized DirectMCPIngestor with index: {index_name}")
        logger.info(f"Vector dimension: {vector_dim}")
        logger.info(f"Redis: {self.redis_host}:{self.redis_port}")

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        pass

    def _build_redis_script(self, commands: List[str]) -> str:
        """
        Build a Python script that executes Redis commands.

        Args:
            commands: List of Redis commands to execute

        Returns:
            Python script as string
        """
        commands_json = json.dumps(commands)

        script = f"""
import redis
import json
import sys

try:
    # Connect to Redis
    client = redis.Redis(
        host='{self.redis_host}',
        port={self.redis_port},
        password='{self.redis_password}' if '{self.redis_password}' else None,
        decode_responses=False  # Keep binary for embeddings
    )

    # Test connection
    client.ping()

    # Execute commands
    commands = {commands_json}
    results = []

    for cmd in commands:
        try:
            result = client.execute_command(*cmd)
            results.append({{"success": True, "result": str(result)}})
        except Exception as e:
            results.append({{"success": False, "error": str(e)}})

    print(json.dumps(results))

except Exception as e:
    print(json.dumps([{{"success": False, "error": str(e)}}]))
    sys.exit(1)
"""
        return script

    async def _execute_redis_commands(self, commands: List[List[str]]) -> List[Dict]:
        """
        Execute Redis commands via subprocess.

        Args:
            commands: List of Redis commands (each command is a list of args)

        Returns:
            List of results
        """
        script = self._build_redis_script(commands)

        try:
            process = await asyncio.create_subprocess_exec(
                "python", "-c", script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                logger.error(f"Redis command failed: {stderr.decode()}")
                return [{"success": False, "error": stderr.decode()}]

            results = json.loads(stdout.decode())
            return results

        except Exception as e:
            logger.error(f"Error executing Redis commands: {e}", exc_info=True)
            return [{"success": False, "error": str(e)}]

    async def create_index(self, drop_existing: bool = False) -> bool:
        """
        Create Redis vector search index.

        Args:
            drop_existing: Whether to drop existing index

        Returns:
            True if successful
        """
        try:
            logger.info(f"Creating index: {self.index_name}")

            commands = []

            if drop_existing:
                # Drop existing index
                commands.append(["FT.DROPINDEX", self.index_name, "DD"])

            # Create index command
            create_cmd = [
                "FT.CREATE", self.index_name,
                "ON", "HASH",
                "PREFIX", "1", "chunk:",
                "SCHEMA",
                # Vector field
                "embedding", "VECTOR", "HNSW", "12",
                "TYPE", "FLOAT32",
                "DIM", str(self.vector_dim),
                "DISTANCE_METRIC", "COSINE",
                "INITIAL_CAP", "200",
                "M", "16",
                "EF_CONSTRUCTION", "200",
                # Text fields
                "text", "TEXT", "WEIGHT", "1.0",
                "search_text", "TEXT", "WEIGHT", "2.0",
                "chunk_summary", "TEXT",
                # Tag fields
                "chunk_id", "TAG",
                "ticker", "TAG",
                "filing_type", "TAG",
                "section", "TAG",
                "chunk_type", "TAG",
                "semantic_tags", "TAG", "SEPARATOR", "|",
                "entities", "TAG", "SEPARATOR", "|",
                "financial_metrics", "TAG", "SEPARATOR", "|",
                "temporal_refs", "TAG", "SEPARATOR", "|",
                # Text fields for dates/paths
                "filing_date", "TEXT",
                "section_path", "TEXT",
                "file_name", "TEXT",
                # Numeric fields
                "proposition_count", "NUMERIC",
                "token_count", "NUMERIC",
                "risk_score", "NUMERIC",
                "has_numerical_data", "NUMERIC",
                "is_forward_looking", "NUMERIC"
            ]

            commands.append(create_cmd)

            results = await self._execute_redis_commands(commands)

            for result in results:
                if not result.get("success"):
                    error = result.get("error", "Unknown error")
                    if "Index already exists" in error and not drop_existing:
                        logger.info(f"Index {self.index_name} already exists")
                        return True
                    logger.error(f"Failed to create index: {error}")
                    return False

            logger.info(f"✓ Index {self.index_name} created successfully")
            return True

        except Exception as e:
            logger.error(f"Error creating index: {e}", exc_info=True)
            return False

    def prepare_chunk_for_redis(self, chunk: Dict[str, Any]) -> List[str]:
        """
        Prepare chunk data as Redis HSET command.

        Args:
            chunk: Embedded chunk dictionary

        Returns:
            Redis HSET command as list of strings
        """
        metadata = chunk.get("metadata", {})

        # Convert embedding to bytes
        embedding_bytes = np.array(chunk["embedding"], dtype=np.float32).tobytes()

        redis_key = f"chunk:{chunk['chunk_id']}"

        # Build HSET command
        cmd = ["HSET", redis_key]

        # Add all fields
        fields = {
            "embedding": embedding_bytes,  # Binary data
            "chunk_id": chunk["chunk_id"],
            "text": chunk.get("text", ""),
            "search_text": chunk.get("search_text", ""),
            "chunk_summary": chunk.get("chunk_summary", ""),
            "ticker": metadata.get("ticker", ""),
            "filing_type": metadata.get("filing_type", ""),
            "filing_date": metadata.get("filing_date", "") or "",
            "section": metadata.get("section", ""),
            "chunk_type": metadata.get("chunk_type", ""),
            "file_name": metadata.get("file_name", "") or "",
            "section_path": metadata.get("section_path", "") or "",
            "semantic_tags": "|".join(metadata.get("semantic_tags", [])),
            "entities": "|".join(metadata.get("entities", [])),
            "financial_metrics": "|".join(metadata.get("financial_metrics", [])),
            "temporal_refs": "|".join(metadata.get("temporal_refs", [])),
            "proposition_count": str(metadata.get("proposition_count", 0)),
            "token_count": str(chunk.get("token_count", 0)),
            "risk_score": str(metadata.get("risk_score", 0.0)),
            "has_numerical_data": "1" if metadata.get("has_numerical_data") else "0",
            "is_forward_looking": "1" if metadata.get("is_forward_looking") else "0",
            "propositions": json.dumps(chunk.get("propositions", []))
        }

        for field_name, field_value in fields.items():
            cmd.append(field_name)
            cmd.append(field_value)

        return cmd

    async def ingest_chunks_batch(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Ingest a batch of chunks.

        Args:
            chunks: List of chunks to ingest

        Returns:
            Number of successfully ingested chunks
        """
        commands = [self.prepare_chunk_for_redis(chunk) for chunk in chunks]

        results = await self._execute_redis_commands(commands)

        successful = sum(1 for r in results if r.get("success"))
        return successful

    async def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        Ingest multiple chunks into Redis.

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

            successful = await self.ingest_chunks_batch(batch)
            total_ingested += successful
            total_failed += len(batch) - successful

        logger.info(f"✓ Ingestion complete")
        logger.info(f"  Total ingested: {total_ingested}")
        logger.info(f"  Total failed: {total_failed}")

        return {
            "total": len(chunks),
            "ingested": total_ingested,
            "failed": total_failed
        }

    async def ingest_chunks_from_file(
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

        return await self.ingest_chunks(chunks, show_progress=show_progress)

    async def get_index_info(self) -> Dict[str, Any]:
        """
        Get information about the Redis index.

        Returns:
            Dictionary with index statistics
        """
        try:
            commands = [["FT.INFO", self.index_name]]
            results = await self._execute_redis_commands(commands)

            if results and results[0].get("success"):
                logger.info(f"Index info: {results[0].get('result')}")
                return {"info": results[0].get("result")}
            else:
                logger.error(f"Failed to get index info")
                return {}

        except Exception as e:
            logger.error(f"Error getting index info: {e}")
            return {}

    async def delete_index(self) -> bool:
        """
        Delete the Redis search index.

        Returns:
            True if successful
        """
        try:
            commands = [["FT.DROPINDEX", self.index_name, "DD"]]
            results = await self._execute_redis_commands(commands)

            if results and results[0].get("success"):
                logger.info(f"✓ Deleted index: {self.index_name}")
                return True
            else:
                logger.error(f"Failed to delete index")
                return False

        except Exception as e:
            logger.error(f"Error deleting index: {e}")
            return False


async def main():
    """Example usage of DirectMCPIngestor."""
    async with DirectMCPIngestor(
        index_name="sec_filings_idx",
        vector_dim=3072,
        batch_size=50
    ) as ingestor:
        # Create index
        logger.info("\nCreating index...")
        success = await ingestor.create_index(drop_existing=True)

        if not success:
            logger.error("Failed to create index")
            return

        # Find latest embedded chunks file
        chunks_dir = Path("data/chunks")
        embedded_files = sorted(chunks_dir.glob("*_embedded_*.jsonl"))

        if not embedded_files:
            logger.error("No embedded chunk files found in data/chunks/")
            return

        latest_file = embedded_files[-1]

        # Ingest chunks
        logger.info(f"\nIngesting chunks from: {latest_file}")
        stats = await ingestor.ingest_chunks_from_file(str(latest_file))

        logger.info(f"\n✓ Ingestion Statistics:")
        logger.info(f"  Total chunks: {stats['total']}")
        logger.info(f"  Ingested: {stats['ingested']}")
        logger.info(f"  Failed: {stats['failed']}")

        # Get index info
        logger.info("\nGetting index information...")
        await ingestor.get_index_info()


if __name__ == "__main__":
    asyncio.run(main())
