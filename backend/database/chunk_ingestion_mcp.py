"""
Chunk Ingestion Module for Redis Vector Store using MCP Server

This module handles ingestion of embedded chunks into Redis using the MCP server.
It uses the OpenAI Agents SDK to communicate with Redis MCP Server for all operations.

Key Features:
- Create Redis vector search index via MCP server
- Ingest embedded chunks with 3072-dim vectors
- Store all metadata fields for filtering
- Batch processing for performance
- Progress tracking and error handling

Usage:
    from backend.database.chunk_ingestion_mcp import MCPChunkIngestor

    ingestor = MCPChunkIngestor()
    await ingestor.initialize()
    await ingestor.ingest_chunks_from_file("data/chunks/TSLA_embedded_20251023.jsonl")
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
from collections import deque

from agents import Agent, Runner
from agents.mcp import MCPServerStdio
from openai.types.responses import ResponseTextDeltaEvent
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MCPChunkIngestor:
    """
    Ingest embedded chunks into Redis vector store using MCP server.

    Uses the Agents SDK to communicate with Redis MCP Server for creating
    indexes and storing vector embeddings with metadata.
    """

    def __init__(
        self,
        index_name: str = "sec_filings_idx",
        vector_dim: int = 3072,
        batch_size: int = 10,
        mcp_server_path: str = "../mcp-redis"
    ):
        """
        Initialize the MCP chunk ingestor.

        Args:
            index_name: Name of the Redis search index
            vector_dim: Dimension of embedding vectors
            batch_size: Number of chunks to process in one batch
            mcp_server_path: Path to MCP server directory
        """
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.batch_size = batch_size
        self.mcp_server_path = mcp_server_path

        self.server = None
        self.agent = None

        logger.info(f"Initialized MCPChunkIngestor with index: {index_name}")
        logger.info(f"Vector dimension: {vector_dim}")

    async def initialize(self):
        """Initialize MCP server connection and agent."""
        try:
            # Get Redis configuration from environment
            redis_host = os.getenv("REDIS_HOST", "localhost")
            redis_port = os.getenv("REDIS_PORT", "6379")
            redis_username = os.getenv("REDIS_USERNAME", "default")
            redis_password = os.getenv("REDIS_PASSWORD", "")

            logger.info(f"Connecting to Redis MCP Server...")
            logger.info(f"  Host: {redis_host}")
            logger.info(f"  Port: {redis_port}")

            # Initialize MCP server
            uv_path = os.path.expanduser("~/.local/bin/uv")
            self.server = MCPServerStdio(
                params={
                    "command": uv_path,
                    "args": [
                        "--directory",
                        self.mcp_server_path,
                        "run",
                        "redis-mcp-server",
                    ],
                    "env": {
                        "REDIS_HOST": redis_host,
                        "REDIS_PORT": redis_port,
                        "REDIS_USERNAME": redis_username,
                        "REDIS_PWD": redis_password,
                    },
                }
            )

            await self.server.connect()
            logger.info("✓ Connected to MCP Server")

            # Create agent
            self.agent = Agent(
                name="Redis Ingestion Agent",
                instructions="""You are a Redis data ingestion assistant.
                You help store SEC filing chunks with vector embeddings and metadata in Redis.
                You can create indexes, store data, and perform searches using Redis commands.
                Always use proper Redis data structures and vector search capabilities.""",
                mcp_servers=[self.server],
            )

            logger.info("✓ Agent initialized")

        except Exception as e:
            logger.error(f"Error initializing MCP connection: {e}", exc_info=True)
            raise

    async def execute_command(self, prompt: str, verbose: bool = False) -> str:
        """
        Execute a command through the MCP agent.

        Args:
            prompt: Command prompt for the agent
            verbose: Whether to print agent responses

        Returns:
            Agent response text
        """
        if not self.agent:
            raise RuntimeError("Agent not initialized. Call initialize() first.")

        try:
            result = Runner.run_streamed(self.agent, prompt)

            response_text = ""
            async for event in result.stream_events():
                if event.type == "raw_response_event" and isinstance(
                    event.data, ResponseTextDeltaEvent
                ):
                    if verbose:
                        print(event.data.delta, end="", flush=True)
                    response_text += event.data.delta

            if verbose:
                print()  # Newline after response

            return response_text.strip()

        except Exception as e:
            logger.error(f"Error executing command: {e}", exc_info=True)
            return f"Error: {str(e)}"

    async def create_index(self, drop_existing: bool = False) -> bool:
        """
        Create Redis vector search index via MCP server.

        Args:
            drop_existing: Whether to drop existing index

        Returns:
            True if successful
        """
        try:
            logger.info(f"Creating index: {self.index_name}")

            if drop_existing:
                drop_prompt = f"""
                Drop the Redis search index '{self.index_name}' if it exists.
                Use the FT.DROPINDEX command.
                """
                await self.execute_command(drop_prompt)
                logger.info("Dropped existing index")

            # Create index with comprehensive schema
            create_prompt = f"""
            Create a Redis vector search index named '{self.index_name}' with the following schema:

            Index prefix: chunk:

            Fields:
            1. embedding - Vector field:
               - Type: FLOAT32
               - Dimension: {self.vector_dim}
               - Algorithm: HNSW
               - Distance metric: COSINE
               - Initial capacity: 200
               - M: 16
               - EF_CONSTRUCTION: 200

            2. Text fields (searchable):
               - text (weight 1.0)
               - search_text (weight 2.0)
               - chunk_summary

            3. Tag fields (exact match):
               - chunk_id
               - ticker
               - filing_type
               - section
               - chunk_type
               - semantic_tags (separator: |)
               - entities (separator: |)
               - financial_metrics (separator: |)
               - temporal_refs (separator: |)

            4. Text fields:
               - filing_date
               - section_path
               - file_name

            5. Numeric fields:
               - proposition_count
               - token_count
               - risk_score
               - has_numerical_data (0 or 1)
               - is_forward_looking (0 or 1)

            Use FT.CREATE command with proper syntax.
            """

            response = await self.execute_command(create_prompt)

            if "error" in response.lower() and "index already exists" not in response.lower():
                logger.error(f"Failed to create index: {response}")
                return False

            logger.info(f"✓ Index {self.index_name} created successfully")
            return True

        except Exception as e:
            logger.error(f"Error creating index: {e}", exc_info=True)
            return False

    def prepare_chunk_data(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare chunk data for Redis storage.

        Args:
            chunk: Embedded chunk dictionary

        Returns:
            Dictionary ready for Redis
        """
        metadata = chunk.get("metadata", {})

        # Convert embedding to base64 for transport
        import base64
        embedding_bytes = np.array(chunk["embedding"], dtype=np.float32).tobytes()
        embedding_b64 = base64.b64encode(embedding_bytes).decode('utf-8')

        return {
            "chunk_id": chunk["chunk_id"],
            "text": chunk.get("text", ""),
            "search_text": chunk.get("search_text", ""),
            "chunk_summary": chunk.get("chunk_summary", ""),
            "ticker": metadata.get("ticker", ""),
            "filing_type": metadata.get("filing_type", ""),
            "filing_date": metadata.get("filing_date", ""),
            "section": metadata.get("section", ""),
            "chunk_type": metadata.get("chunk_type", ""),
            "file_name": metadata.get("file_name", ""),
            "section_path": metadata.get("section_path", ""),
            "semantic_tags": "|".join(metadata.get("semantic_tags", [])),
            "entities": "|".join(metadata.get("entities", [])),
            "financial_metrics": "|".join(metadata.get("financial_metrics", [])),
            "temporal_refs": "|".join(metadata.get("temporal_refs", [])),
            "proposition_count": metadata.get("proposition_count", 0),
            "token_count": chunk.get("token_count", 0),
            "risk_score": metadata.get("risk_score", 0.0),
            "has_numerical_data": 1 if metadata.get("has_numerical_data") else 0,
            "is_forward_looking": 1 if metadata.get("is_forward_looking") else 0,
            "propositions": json.dumps(chunk.get("propositions", [])),
            "embedding_b64": embedding_b64
        }

    async def ingest_chunk(self, chunk: Dict[str, Any]) -> bool:
        """
        Ingest a single chunk into Redis.

        Args:
            chunk: Embedded chunk dictionary

        Returns:
            True if successful
        """
        try:
            chunk_data = self.prepare_chunk_data(chunk)
            redis_key = f"chunk:{chunk_data['chunk_id']}"

            # Build HSET command
            fields_json = json.dumps(chunk_data, indent=2)

            prompt = f"""
            Store the following chunk data in Redis using HSET command.

            Key: {redis_key}

            Fields (store each field separately):
            {fields_json}

            Important:
            - The embedding_b64 field contains base64-encoded FLOAT32 vector data
            - Decode it and store as binary data for the 'embedding' field
            - Store all other fields as text/numeric values

            Use HSET {redis_key} field1 value1 field2 value2 ... format
            """

            response = await self.execute_command(prompt)
            return "error" not in response.lower()

        except Exception as e:
            logger.error(f"Error ingesting chunk {chunk.get('chunk_id')}: {e}")
            return False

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
        logger.info(f"Ingesting {len(chunks)} chunks into Redis via MCP")

        total_ingested = 0
        total_failed = 0

        # Process in batches
        iterator = tqdm(chunks, desc="Ingesting chunks", disable=not show_progress)

        for chunk in iterator:
            success = await self.ingest_chunk(chunk)
            if success:
                total_ingested += 1
            else:
                total_failed += 1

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

    async def search_chunks(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using natural language query.

        Args:
            query_text: Natural language search query
            top_k: Number of results to return
            filters: Optional filters

        Returns:
            List of matching chunks
        """
        try:
            filter_desc = ""
            if filters:
                filter_desc = f"Apply these filters: {json.dumps(filters)}"

            prompt = f"""
            Search the Redis vector index '{self.index_name}' for chunks related to:
            "{query_text}"

            Return top {top_k} results.
            {filter_desc}

            For each result, show:
            - chunk_id
            - text (first 150 characters)
            - ticker
            - filing_type
            - section
            - score

            Use FT.SEARCH with KNN vector similarity.
            """

            response = await self.execute_command(prompt)

            # Parse response (this is simplified - in production you'd parse the actual Redis response)
            logger.info(f"Search results:\n{response}")

            return []  # TODO: Parse actual results from MCP response

        except Exception as e:
            logger.error(f"Error searching chunks: {e}")
            return []

    async def get_index_info(self) -> Dict[str, Any]:
        """
        Get information about the Redis index.

        Returns:
            Dictionary with index statistics
        """
        try:
            prompt = f"""
            Get information about the Redis search index '{self.index_name}'.
            Use FT.INFO command.
            Show number of documents, index size, and other relevant stats.
            """

            response = await self.execute_command(prompt)
            logger.info(f"Index info:\n{response}")

            return {"response": response}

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
            prompt = f"""
            Delete the Redis search index '{self.index_name}' including all documents.
            Use FT.DROPINDEX {self.index_name} DD command.
            """

            response = await self.execute_command(prompt)

            if "error" not in response.lower():
                logger.info(f"✓ Deleted index: {self.index_name}")
                return True
            else:
                logger.error(f"Failed to delete index: {response}")
                return False

        except Exception as e:
            logger.error(f"Error deleting index: {e}")
            return False

    async def close(self):
        """Close MCP server connection."""
        if self.server:
            try:
                await self.server.close()
                logger.info("✓ MCP Server disconnected")
            except AttributeError:
                logger.info("✓ MCP Server session ended")


async def main():
    """Example usage of MCPChunkIngestor."""
    # Initialize ingestor
    ingestor = MCPChunkIngestor(
        index_name="sec_filings_idx",
        vector_dim=3072,
        batch_size=10,
        mcp_server_path="../mcp-server"  # Adjust path as needed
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
        if total_stats['total'] > 0:
            logger.info(f"  Success rate: {total_stats['ingested']/total_stats['total']*100:.1f}%")

        # Get index info
        logger.info("\nGetting index information...")
        await ingestor.get_index_info()

        # Test search
        logger.info("\nTesting search...")
        await ingestor.search_chunks(
            "What are Tesla's main risk factors?",
            top_k=3
        )

    except Exception as e:
        logger.error(f"Error in main: {e}", exc_info=True)

    finally:
        # Close connection
        await ingestor.close()


if __name__ == "__main__":
    asyncio.run(main())
