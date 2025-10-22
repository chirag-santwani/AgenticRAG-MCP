from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from backend.agents.sec_agent import sec_agent
from backend.database.redis_client import redis_client
from backend.database.vector_store import vector_store
from backend.data_pipeline.downloader import SECDownloader
from backend.data_pipeline.parser import SECFilingParser
from backend.data_pipeline.chunker import TextChunker
from backend.data_pipeline.embedder import Embedder
from pathlib import Path

app = FastAPI(
    title="Agentic RAG SEC Analyzer API",
    description="API for analyzing SEC filings using Agentic RAG",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class QueryRequest(BaseModel):
    question: str
    chat_history: Optional[List[Dict[str, str]]] = None


class QueryResponse(BaseModel):
    answer: str
    success: bool
    error: Optional[str] = None


class DownloadRequest(BaseModel):
    tickers: List[str] = ["TSLA", "NVDA", "NFLX"]
    filing_types: List[str] = ["10-K", "10-Q", "8-K"]
    num_filings: int = 3


class DownloadResponse(BaseModel):
    results: Dict[str, Dict[str, int]]
    success: bool


class IngestRequest(BaseModel):
    use_sections: bool = True


class IngestResponse(BaseModel):
    total_chunks: int
    success: bool
    message: str


# Health check endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Agentic RAG SEC Analyzer API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    redis_status = redis_client.ping()
    return {
        "status": "healthy",
        "redis_connected": redis_status,
    }


# Query endpoints
@app.post("/query", response_model=QueryResponse)
async def query_filings(request: QueryRequest):
    """
    Query SEC filings using the agentic RAG system.

    Args:
        request: Query request with question and optional chat history

    Returns:
        Answer from the agent
    """
    try:
        response = sec_agent.query(request.question, request.chat_history)
        return QueryResponse(
            answer=response["answer"],
            success=response["success"],
            error=response.get("error"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Data pipeline endpoints
@app.post("/download", response_model=DownloadResponse)
async def download_filings(request: DownloadRequest):
    """
    Download SEC filings for specified companies.

    Args:
        request: Download configuration

    Returns:
        Download results
    """
    try:
        downloader = SECDownloader()
        results = downloader.download_multiple_companies(
            tickers=request.tickers,
            filing_types=request.filing_types,
            num_filings=request.num_filings,
        )
        return DownloadResponse(results=results, success=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_filings(request: IngestRequest):
    """
    Parse, chunk, embed, and store downloaded filings in vector database.

    Args:
        request: Ingestion configuration

    Returns:
        Ingestion results
    """
    try:
        # Parse filings
        parser = SECFilingParser()
        documents = parser.parse_directory(Path("data/filings"))

        if not documents:
            return IngestResponse(
                total_chunks=0,
                success=False,
                message="No documents found to ingest",
            )

        # Chunk documents
        chunker = TextChunker()
        chunks = chunker.chunk_documents(documents, use_sections=request.use_sections)

        if not chunks:
            return IngestResponse(
                total_chunks=0,
                success=False,
                message="No chunks generated",
            )

        # Generate embeddings
        embedder = Embedder()
        chunks_with_embeddings = embedder.embed_chunks(chunks)

        # Prepare data for vector store
        texts = [chunk["text"] for chunk in chunks_with_embeddings]
        embeddings = [chunk["embedding"] for chunk in chunks_with_embeddings]
        metadatas = [
            {
                "company": chunk.get("company", ""),
                "filing_type": chunk.get("filing_type", ""),
                "filing_date": chunk.get("filing_date", ""),
                "document_id": chunk.get("file_name", ""),
                "chunk_index": chunk.get("chunk_index", 0),
            }
            for chunk in chunks_with_embeddings
        ]

        # Create index if it doesn't exist
        vector_store.create_index()

        # Add to vector store
        success = vector_store.add_documents(texts, embeddings, metadatas)

        return IngestResponse(
            total_chunks=len(chunks),
            success=success,
            message=f"Successfully ingested {len(chunks)} chunks",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/vector-store")
async def clear_vector_store():
    """Delete the vector store index and all data."""
    try:
        success = vector_store.delete_index()
        return {"success": success, "message": "Vector store cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/vector-store/info")
async def vector_store_info():
    """Get information about the vector store."""
    try:
        client = redis_client.get_client()
        info = client.ft(vector_store.index_name).info()
        return {"info": info}
    except Exception as e:
        return {"error": str(e), "message": "Vector store index may not exist yet"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
