from typing import List, Dict, Any, Optional
from langchain.tools import tool
from backend.database.vector_store import vector_store
from backend.data_pipeline.embedder import Embedder


# Initialize embedder
embedder = Embedder()


@tool
def search_sec_filings(
    query: str,
    top_k: int = 5,
    company: Optional[str] = None,
    filing_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Search SEC filings using semantic search.

    Args:
        query: The search query
        top_k: Number of results to return (default: 5)
        company: Optional company ticker to filter by (e.g., 'TSLA', 'NVDA', 'NFLX')
        filing_type: Optional filing type to filter by (e.g., '10-K', '10-Q', '8-K')

    Returns:
        List of relevant document chunks with metadata
    """
    # Generate query embedding
    query_embedding = embedder.embed_text(query)

    if not query_embedding:
        return []

    # Build filters
    filters = {}
    if company:
        filters["company"] = company
    if filing_type:
        filters["filing_type"] = filing_type

    # Search vector store
    results = vector_store.search(query_embedding, top_k=top_k, filters=filters)

    return results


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
