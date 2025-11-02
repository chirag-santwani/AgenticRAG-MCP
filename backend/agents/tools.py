from typing import List, Dict, Any, Optional
from langchain.tools import tool
from backend.data_pipeline.embedder import ChunkEmbedder
import numpy as np
import asyncio
import os
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
import json


# Initialize embedder
embedder = ChunkEmbedder()
INDEX_NAME = "sec_filings_idx"

# MCP session will be initialized lazily
_mcp_session = None
_mcp_context = None


async def get_mcp_session():
    """Get or create MCP session for Redis operations."""
    global _mcp_session, _mcp_context

    if _mcp_session is not None:
        return _mcp_session

    # Get Redis configuration
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = os.getenv("REDIS_PORT", "6379")
    redis_password = os.getenv("REDIS_PASSWORD", "")
    redis_url = f"redis://:{redis_password}@{redis_host}:{redis_port}/0"

    # Configure MCP server
    uvx_path = os.path.expanduser("~/.local/bin/uvx")
    server_params = StdioServerParameters(
        command=uvx_path,
        args=[
            "--from", "redis-mcp-server@latest",
            "redis-mcp-server",
            "--url", redis_url
        ],
        env=None
    )

    # Create stdio client
    _mcp_context = stdio_client(server_params)
    read_stream, write_stream = await _mcp_context.__aenter__()

    # Create client session
    session_context = ClientSession(read_stream, write_stream)
    _mcp_session = await session_context.__aenter__()

    # Initialize session
    await _mcp_session.initialize()

    return _mcp_session


async def _search_via_mcp(
    query_embedding: List[float],
    top_k: int,
    company: Optional[str],
    filing_type: Optional[str]
) -> List[Dict[str, Any]]:
    """Internal async function to search via MCP."""
    try:
        session = await get_mcp_session()

        # Increase k when filters are present to account for post-filtering
        # Retrieve more results from MCP so we have enough after filtering
        search_k = top_k * 10 if (company or filing_type) else top_k

        # Call MCP vector_search_hash tool
        result = await session.call_tool(
            "vector_search_hash",
            arguments={
                "query_vector": query_embedding,
                "index_name": INDEX_NAME,
                "vector_field": "embedding",
                "k": search_k,
                "return_fields": [
                    "text", "search_text", "chunk_summary", "ticker",
                    "filing_type", "filing_date", "section", "chunk_type",
                    "semantic_tags", "proposition_count"
                ]
            }
        )

        # Parse MCP result
        # Each content.text contains ONE document as JSON
        if result and hasattr(result, 'content'):
            filtered_results = []

            for content in result.content:
                if hasattr(content, 'text'):
                    # Each content.text is a JSON string representing ONE document
                    doc = json.loads(content.text)

                    # Check if doc is an error message
                    if isinstance(doc, str):
                        print(f"MCP returned error: {doc}")
                        continue

                    # Doc is a dict with fields from Redis: id, score, text, ticker, etc.
                    if not isinstance(doc, dict):
                        continue

                    # Extract and normalize fields
                    doc_data = {
                        "text": doc.get('text', ''),
                        "search_text": doc.get('search_text', doc.get('text', '')),
                        "chunk_summary": doc.get('chunk_summary', ''),
                        "ticker": doc.get('ticker', ''),
                        "filing_type": doc.get('filing_type', ''),
                        "filing_date": doc.get('filing_date', ''),
                        "section": doc.get('section', ''),
                        "chunk_type": doc.get('chunk_type', ''),
                        "semantic_tags": doc.get('semantic_tags', ''),
                        "proposition_count": int(doc.get('proposition_count', 0)) if doc.get('proposition_count') else 0,
                        "score": float(doc.get('score', 0.0)) if doc.get('score') else 0.0,
                    }

                    # Check filters
                    if company and doc_data['ticker'] != company:
                        continue
                    if filing_type and doc_data['filing_type'] != filing_type:
                        continue

                    filtered_results.append(doc_data)

            return filtered_results[:top_k]

        return []

    except Exception as e:
        print(f"Error in MCP search: {e}")
        import traceback
        traceback.print_exc()
        return []


@tool
def search_sec_filings(
    query: str,
    top_k: int = 5,
    company: Optional[str] = None,
    filing_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Search SEC filings using semantic search with Agentic RAG via MCP.

    Args:
        query: The search query
        top_k: Number of results to return (default: 5)
        company: Optional company ticker to filter by (e.g., 'AAPL', 'WMT', 'TSLA')
        filing_type: Optional filing type to filter by (e.g., '10-K', '10-Q', '8-K')

    Returns:
        List of relevant document chunks with metadata and semantic propositions
    """
    try:
        # Generate query embedding
        query_embedding = embedder.generate_embedding(query)

        if not query_embedding or len(query_embedding) == 0:
            return []

        # Run async MCP search in event loop
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If loop is already running, create a new thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    asyncio.run,
                    _search_via_mcp(query_embedding, top_k, company, filing_type)
                )
                return future.result()
        else:
            return loop.run_until_complete(
                _search_via_mcp(query_embedding, top_k, company, filing_type)
            )

    except Exception as e:
        print(f"Error searching SEC filings: {e}")
        return []


@tool
def get_filing_metadata(company: str, filing_type: str) -> str:
    """
    Get metadata about available filings for a company.

    Args:
        company: Company ticker (e.g., 'TSLA', 'NVDA', 'NFLX')
        filing_type: Filing type (e.g., '10-K', '10-Q', '8-K')

    Returns:
        Information about available filings
    """
    # This is a placeholder - would need to implement actual metadata retrieval
    return f"Metadata for {company} {filing_type} filings: Available in vector store"


@tool
def compare_companies(
    query: str, companies: List[str], top_k_per_company: int = 3
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compare information across multiple companies.

    Args:
        query: The comparison query
        companies: List of company tickers to compare
        top_k_per_company: Number of results per company

    Returns:
        Dictionary mapping company ticker to relevant chunks
    """
    results = {}

    for company in companies:
        company_results = search_sec_filings(
            query=query, top_k=top_k_per_company, company=company
        )
        results[company] = company_results

    return results


@tool
def extract_financial_metrics(company: str, metric_type: str) -> str:
    """
    Extract specific financial metrics from company filings.

    Args:
        company: Company ticker (e.g., 'TSLA', 'NVDA', 'NFLX')
        metric_type: Type of metric (e.g., 'revenue', 'profit', 'debt')

    Returns:
        Financial metric information
    """
    # Search for financial information
    query = f"{metric_type} financial data"
    results = search_sec_filings(query=query, company=company, top_k=3)

    if not results:
        return f"No financial data found for {company}"

    # Combine results
    combined_text = "\n\n".join([r["text"][:500] for r in results])
    return f"Financial metrics for {company} ({metric_type}):\n{combined_text}"


# List of available tools for the agent
agent_tools = [
    search_sec_filings,
    get_filing_metadata,
    compare_companies,
    extract_financial_metrics,
]
