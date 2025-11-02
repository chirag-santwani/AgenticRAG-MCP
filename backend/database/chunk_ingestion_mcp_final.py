"""
Chunk Ingestion Module for Redis Vector Store using Redis MCP Server

This module uses the official Redis MCP server (https://github.com/redis/mcp-redis)
for all Redis operations through the MCP protocol.

Prerequisites:
    1. Install Redis MCP server: pip install redis-mcp-server
    2. Ensure Redis is running: docker-compose up -d redis
    3. Install MCP Python SDK: pip install mcp

Usage:
    ingestor = MCPChunkIngestor()
    await ingestor.initialize()
    await ingestor.create_index()
    await ingestor.ingest_chunks_from_file("data/chunks/TSLA_embedded.jsonl")
"""

import os
import json
import asyncio
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MCPChunkIngestor:
    """
    Async chunk ingestor for Redis using Redis MCP Server.

    All Redis operations are performed through MCP tools:
    - create_vector_index_hash: Create vector search index
    - set_vector_in_hash: Store vector embeddings
    - hset: Store metadata fields
    - vector_search_hash: Perform vector searches
    - get_index_info: Retrieve index statistics
    """

    def __init__(
        self,
        index_name: str = "sec_filings_idx",
        vector_dim: int = 3072,
        batch_size: int = 50,
        redis_url: Optional[str] = None
    ):
        """
        Initialize the MCP chunk ingestor.

        Args:
            index_name: Name of the Redis search index
            vector_dim: Dimension of embedding vectors
            batch_size: Number of chunks to process in one batch
            redis_url: Redis connection URL (default: from env vars)
        """
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.batch_size = batch_size

        # MCP client session
        self.session: Optional[ClientSession] = None
        self._read_stream = None
        self._write_stream = None

        # Get Redis configuration
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = os.getenv("REDIS_PORT", "6379")
        redis_password = os.getenv("REDIS_PASSWORD", "")

        if redis_url:
            self.redis_url = redis_url
        else:
            if redis_password:
                self.redis_url = f"redis://:{redis_password}@{redis_host}:{redis_port}/0"
            else:
                self.redis_url = f"redis://{redis_host}:{redis_port}/0"

        logger.info(f"Initialized MCPChunkIngestor with Redis MCP Server")
        logger.info(f"Index: {index_name}, Vector dimension: {vector_dim}")

    async def initialize(self):
        """Initialize MCP client session with Redis MCP server."""
        try:
            logger.info(f"Connecting to Redis MCP server...")
            logger.info(f"Redis URL: {self.redis_url}")

            # Configure MCP server parameters
            server_params = StdioServerParameters(
                command="uvx",
                args=[
                    "--from", "redis-mcp-server@latest",
                    "redis-mcp-server",
                    "--url", self.redis_url
                ],
                env=None
            )

            # Create stdio client
            stdio_context = stdio_client(server_params)
            self._read_stream, self._write_stream = await stdio_context.__aenter__()

            # Create client session
            session_context = ClientSession(self._read_stream, self._write_stream)
            self.session = await session_context.__aenter__()

            # Initialize session
            await self.session.initialize()

            # List available tools
            tools_response = await self.session.list_tools()
            tool_names = [tool.name for tool in tools_response.tools]
            logger.info(f"✓ Connected to Redis MCP server")
            logger.info(f"  Available tools: {len(tool_names)}")

            # Verify required tools are available
            required_tools = [
                "create_vector_index_hash",
                "set_vector_in_hash",
                "hset",
                "hgetall",
                "get_index_info"
            ]

            missing_tools = [t for t in required_tools if t not in tool_names]
            if missing_tools:
                raise RuntimeError(f"Required MCP tools not available: {missing_tools}")

            logger.info(f"  All required tools available ✓")

        except Exception as e:
            logger.error(f"Error connecting to Redis MCP server: {e}", exc_info=True)
            raise

    async def create_index(self, drop_existing: bool = False) -> bool:
        """
        Create Redis vector search index using MCP tool.

        Args:
            drop_existing: Whether to drop existing index

        Returns:
            True if successful
        """
        try:
            logger.info(f"Creating vector index: {self.index_name}")

            if drop_existing:
                try:
                    # Note: Redis MCP doesn't have explicit drop index tool
                    # Index will be replaced if it exists
                    logger.info("drop_existing=True, will replace existing index if present")
                except Exception:
                    pass

            # Create vector index using MCP tool
            result = await self.session.call_tool(
                name="create_vector_index_hash",
                arguments={
                    "index_name": self.index_name,
                    "prefix": "chunk:",
                    "vector_field": "embedding",
                    "dim": self.vector_dim,
                    "distance_metric": "COSINE"
                }
            )

            # Check result
            if result.content:
                response_text = result.content[0].text if result.content else ""
                logger.info(f"✓ {response_text}")

                if "error" in response_text.lower() and "already exists" not in response_text.lower():
                    logger.error(f"Index creation failed: {response_text}")
                    return False

                return True
            else:
                logger.error("No response from create_vector_index_hash tool")
                return False

        except Exception as e:
            logger.error(f"Error creating index: {e}", exc_info=True)
            return False

    async def ingest_chunk(self, chunk: Dict[str, Any]) -> bool:
        """
        Ingest a single chunk into Redis using MCP tools.

        Args:
            chunk: Embedded chunk dictionary

        Returns:
            True if successful
        """
        try:
            chunk_id = chunk["chunk_id"]
            redis_key = f"chunk:{chunk_id}"
            metadata = chunk.get("metadata", {})

            # 1. Store vector embedding using set_vector_in_hash tool
            result = await self.session.call_tool(
                name="set_vector_in_hash",
                arguments={
                    "name": redis_key,
                    "vector": chunk["embedding"],
                    "vector_field": "embedding"
                }
            )

            if not result.content or result.isError:
                logger.error(f"Failed to store vector for {chunk_id}")
                return False

            # 2. Store text fields using hset tool
            text_fields = {
                "chunk_id": chunk_id,
                "text": chunk.get("text", ""),
                "search_text": chunk.get("search_text", ""),
                "chunk_summary": chunk.get("chunk_summary", ""),
            }

            for key, value in text_fields.items():
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": key,
                        "value": str(value)
                    }
                )

            # 3. Store metadata - categorical fields
            categorical_fields = {
                "ticker": metadata.get("ticker", ""),
                "filing_type": metadata.get("filing_type", ""),
                "filing_date": metadata.get("filing_date", ""),
                "section": metadata.get("section", ""),
                "chunk_type": metadata.get("chunk_type", ""),
                "file_name": metadata.get("file_name", ""),
                "section_path": metadata.get("section_path", ""),
            }

            for key, value in categorical_fields.items():
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": key,
                        "value": str(value)
                    }
                )

            # 4. Store metadata - array fields (pipe-separated)
            array_fields = {
                "semantic_tags": "|".join(metadata.get("semantic_tags", [])),
                "entities": "|".join(metadata.get("entities", [])),
                "financial_metrics": "|".join(metadata.get("financial_metrics", [])),
                "temporal_refs": "|".join(metadata.get("temporal_refs", [])),
            }

            for key, value in array_fields.items():
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": key,
                        "value": value
                    }
                )

            # 5. Store metadata - numeric fields
            numeric_fields = {
                "proposition_count": str(metadata.get("proposition_count", 0)),
                "token_count": str(chunk.get("token_count", 0)),
                "risk_score": str(metadata.get("risk_score", 0.0)),
            }

            for key, value in numeric_fields.items():
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": key,
                        "value": value
                    }
                )

            # 6. Store metadata - boolean fields (as 0/1)
            boolean_fields = {
                "has_numerical_data": "1" if metadata.get("has_numerical_data") else "0",
                "is_forward_looking": "1" if metadata.get("is_forward_looking") else "0",
            }

            for key, value in boolean_fields.items():
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": key,
                        "value": value
                    }
                )

            # 7. Store propositions as JSON string
            if chunk.get("propositions"):
                await self.session.call_tool(
                    name="hset",
                    arguments={
                        "name": redis_key,
                        "key": "propositions",
                        "value": json.dumps(chunk["propositions"])
                    }
                )

            return True

        except Exception as e:
            logger.error(f"Error ingesting chunk {chunk.get('chunk_id')}: {e}")
            return False

    async def ingest_chunks_batch(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Ingest a batch of chunks using concurrent MCP calls.

        Args:
            chunks: List of chunks to ingest

        Returns:
            Number of successfully ingested chunks
        """
        try:
            # Create tasks for concurrent ingestion
            tasks = [self.ingest_chunk(chunk) for chunk in chunks]

            # Execute concurrently
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Count successes
            successful = sum(1 for r in results if r is True)

            return successful

        except Exception as e:
            logger.error(f"Error ingesting batch: {e}")
            return 0

    async def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        Ingest multiple chunks into Redis using MCP tools.

        Args:
            chunks: List of embedded chunk dictionaries
            show_progress: Whether to show progress bar

        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"Ingesting {len(chunks)} chunks via Redis MCP")
        logger.info(f"⚠️  Note: MCP ingestion is slower than direct Redis client")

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
        Get information about the Redis index using MCP tool.

        Returns:
            Dictionary with index statistics
        """
        try:
            result = await self.session.call_tool(
                name="get_index_info",
                arguments={
                    "index_name": self.index_name
                }
            )

            if result.content:
                info_text = result.content[0].text if result.content else ""
                # Parse the JSON response
                try:
                    info_dict = json.loads(info_text)
                    return info_dict
                except json.JSONDecodeError:
                    return {"raw_response": info_text}
            else:
                return {}

        except Exception as e:
            logger.error(f"Error getting index info: {e}")
            return {}

    async def vector_search(
        self,
        query_vector: List[float],
        k: int = 5,
        return_fields: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform vector similarity search using MCP tool.

        Args:
            query_vector: Query embedding vector
            k: Number of results to return
            return_fields: Fields to include in results

        Returns:
            List of search results
        """
        try:
            if return_fields is None:
                return_fields = [
                    "chunk_id", "text", "ticker", "filing_type",
                    "section", "chunk_summary", "filing_date"
                ]

            result = await self.session.call_tool(
                name="vector_search_hash",
                arguments={
                    "query_vector": query_vector,
                    "index_name": self.index_name,
                    "vector_field": "embedding",
                    "k": k,
                    "return_fields": return_fields
                }
            )

            if result.content:
                results_text = result.content[0].text if result.content else "[]"
                try:
                    results = json.loads(results_text)
                    return results
                except json.JSONDecodeError:
                    logger.error(f"Failed to parse search results: {results_text}")
                    return []
            else:
                return []

        except Exception as e:
            logger.error(f"Error performing vector search: {e}")
            return []

    async def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a chunk by ID using MCP tool.

        Args:
            chunk_id: Chunk identifier

        Returns:
            Chunk data dictionary or None
        """
        try:
            result = await self.session.call_tool(
                name="hgetall",
                arguments={
                    "name": f"chunk:{chunk_id}"
                }
            )

            if result.content:
                chunk_text = result.content[0].text if result.content else "{}"
                try:
                    chunk_data = json.loads(chunk_text)
                    return chunk_data
                except json.JSONDecodeError:
                    return None
            else:
                return None

        except Exception as e:
            logger.error(f"Error getting chunk {chunk_id}: {e}")
            return None

    async def close(self):
        """Close MCP client session."""
        try:
            if self.session:
                await self.session.__aexit__(None, None, None)
                logger.info("✓ MCP session closed")

            if self._read_stream:
                await self._read_stream.__aexit__(None, None, None)

        except Exception as e:
            logger.error(f"Error closing MCP session: {e}")


async def main():
    """Example usage of MCPChunkIngestor with Redis MCP."""
    ingestor = MCPChunkIngestor(
        index_name="sec_filings_idx",
        vector_dim=3072,
        batch_size=10  # Reduced batch size for MCP (slower than direct client)
    )

    try:
        # Initialize MCP connection
        await ingestor.initialize()

        # Create index
        logger.info("\nCreating index...")
        success = await ingestor.create_index(drop_existing=True)

        if not success:
            logger.error("Failed to create index")
            return

        # Find all embedded chunks files
        chunks_dir = Path("data/chunks")
        embedded_files = sorted(chunks_dir.glob("*_embedded_*.jsonl"))

        if not embedded_files:
            logger.error("No embedded chunk files found in data/chunks/")
            return

        logger.info(f"\nFound {len(embedded_files)} embedded files to ingest")

        # Ingest all files
        total_stats = {"total": 0, "ingested": 0, "failed": 0}

        for i, embedded_file in enumerate(embedded_files, 1):
            logger.info(f"\n[{i}/{len(embedded_files)}] Ingesting: {embedded_file.name}")
            stats = await ingestor.ingest_chunks_from_file(str(embedded_file))

            total_stats["total"] += stats["total"]
            total_stats["ingested"] += stats["ingested"]
            total_stats["failed"] += stats["failed"]

            logger.info(f"  ✓ {stats['ingested']}/{stats['total']} chunks ingested")

        logger.info(f"\n✓ Overall Ingestion Statistics:")
        logger.info(f"  Total chunks: {total_stats['total']}")
        logger.info(f"  Ingested: {total_stats['ingested']}")
        logger.info(f"  Failed: {total_stats['failed']}")
        logger.info(f"  Success rate: {total_stats['ingested']/total_stats['total']*100:.1f}%")

        # Get index info
        logger.info("\nIndex Information:")
        info = await ingestor.get_index_info()
        logger.info(f"  {json.dumps(info, indent=2)}")

    except Exception as e:
        logger.error(f"Error in main: {e}", exc_info=True)

    finally:
        # Close connection
        await ingestor.close()


if __name__ == "__main__":
    asyncio.run(main())
