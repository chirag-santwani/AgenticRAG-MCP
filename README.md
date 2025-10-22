# Agentic RAG PoC - SEC Filings Analyzer

A Proof of Concept for an Agentic RAG (Retrieval-Augmented Generation) system that analyzes SEC filings (10-K, 10-Q, 8-K) for Tesla, Nvidia, and Netflix using Redis Vector Database, MCP Server, and GPT-4o-mini.

## Architecture Overview

### Tech Stack
- **Language**: Python 3.10+
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **LLM Framework**: LangChain
- **LLM**: GPT-4o-mini
- **Embeddings**: OpenAI text-embedding-3-large (3072 dimensions)
- **Vector DB**: Redis with RediSearch
- **Connection Layer**: Redis MCP Server (Docker)
- **Data Source**: SEC EDGAR

## Project Structure

```
agentic-rag-poc/
├── backend/
│   ├── app.py                 # FastAPI main
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── sec_agent.py       # Main agent logic
│   │   └── tools.py           # Agent tools
│   ├── data_pipeline/
│   │   ├── __init__.py
│   │   ├── downloader.py      # SEC filing downloader
│   │   ├── parser.py          # Document parser
│   │   ├── chunker.py         # Text chunking with context
│   │   └── embedder.py        # Embedding generation
│   ├── database/
│   │   ├── __init__.py
│   │   ├── redis_client.py    # Redis connection via MCP
│   │   └── vector_store.py    # Vector operations
│   └── config/
│       └── settings.py        # Configuration
├── frontend/
│   └── streamlit_app.py       # Streamlit UI
├── data/
│   └── filings/               # Downloaded filings
├── notebooks/
│   └── testing.ipynb          # Testing notebook
├── docker-compose.yml         # For Redis & MCP
├── requirements.txt
└── .env                       # API keys
```

## Getting Started

### Prerequisites
- Python 3.10 or higher
- Docker and Docker Compose
- OpenAI API key

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd AgenticRAG-MCP
   ```

2. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key and other configurations
   ```

3. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Start Redis and MCP Server**
   ```bash
   docker-compose up -d
   ```

### Running the Application

1. **Start the FastAPI backend**
   ```bash
   cd backend
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Start the Streamlit frontend**
   ```bash
   cd frontend
   streamlit run streamlit_app.py
   ```

3. **Access the applications**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:8000
   - API Docs: http://localhost:8000/docs
   - RedisInsight: http://localhost:8001

## Features

- **Automated SEC Filing Downloads**: Downloads 10-K, 10-Q, and 8-K filings for Tesla, Nvidia, and Netflix
- **Intelligent Document Parsing**: Extracts and processes relevant sections from SEC filings
- **Context-Aware Chunking**: Splits documents into meaningful chunks while preserving context
- **Vector Search**: Uses Redis vector database for efficient similarity search
- **Agentic RAG**: LangChain-powered agent for intelligent query processing
- **Interactive UI**: Streamlit-based interface for querying and analysis

## Components

### Backend
- **FastAPI Server**: RESTful API for data ingestion and querying
- **SEC Agent**: LangChain agent with custom tools for SEC filing analysis
- **Data Pipeline**: Downloads, parses, chunks, and embeds SEC documents
- **Vector Store**: Redis-based vector database for embeddings

### Frontend
- **Streamlit App**: Interactive UI for querying SEC filings
- **Visualization**: Display results, citations, and document metadata

## Configuration

Key configuration options in `.env`:
- `OPENAI_API_KEY`: Your OpenAI API key
- `REDIS_HOST`, `REDIS_PORT`: Redis connection details
- `EMBEDDING_MODEL`: OpenAI embedding model (text-embedding-3-large)
- `LLM_MODEL`: LLM model (gpt-4o-mini)
- `CHUNK_SIZE`, `CHUNK_OVERLAP`: Text chunking parameters

## Development

### Testing
```bash
pytest
```

### Jupyter Notebooks
Explore the `notebooks/` directory for testing and experimentation.

## License

This is a Proof of Concept project for demonstration purposes.

## Acknowledgments

- SEC EDGAR for providing public access to company filings
- OpenAI for LLM and embedding models
- Redis for vector database capabilities
- LangChain for agent framework
