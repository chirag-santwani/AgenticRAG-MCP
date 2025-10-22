import streamlit as st
import requests
from typing import Dict, Any
import json

# Configuration
BACKEND_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="SEC Filings Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def check_backend_health() -> bool:
    """Check if backend is accessible."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def query_backend(question: str) -> Dict[str, Any]:
    """Send query to backend."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": question},
            timeout=30,
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"success": False, "answer": f"Error: {response.status_code}"}
    except Exception as e:
        return {"success": False, "answer": f"Error connecting to backend: {str(e)}"}


def download_filings(tickers: list, filing_types: list, num_filings: int) -> Dict[str, Any]:
    """Download SEC filings."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/download",
            json={
                "tickers": tickers,
                "filing_types": filing_types,
                "num_filings": num_filings,
            },
            timeout=300,
        )
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}


def ingest_filings(use_sections: bool = True) -> Dict[str, Any]:
    """Ingest downloaded filings into vector store."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/ingest",
            json={"use_sections": use_sections},
            timeout=300,
        )
        return response.json()
    except Exception as e:
        return {"success": False, "message": str(e)}


# Main app
def main():
    # Header
    st.markdown('<p class="main-header">📊 SEC Filings Analyzer</p>', unsafe_allow_html=True)
    st.markdown(
        "Analyze SEC filings (10-K, 10-Q, 8-K) for Tesla, Nvidia, and Netflix using Agentic RAG"
    )

    # Check backend health
    if not check_backend_health():
        st.error("⚠️ Backend is not accessible. Please make sure the FastAPI server is running.")
        st.code("cd backend && uvicorn app:app --reload", language="bash")
        return

    # Sidebar
    with st.sidebar:
        st.markdown("### 🛠️ Data Management")

        st.markdown("#### Download Filings")
        tickers = st.multiselect(
            "Companies",
            ["TSLA", "NVDA", "NFLX"],
            default=["TSLA", "NVDA", "NFLX"],
        )
        filing_types = st.multiselect(
            "Filing Types", ["10-K", "10-Q", "8-K"], default=["10-K", "10-Q", "8-K"]
        )
        num_filings = st.slider("Number per type", 1, 10, 3)

        if st.button("Download Filings", type="primary"):
            with st.spinner("Downloading filings..."):
                result = download_filings(tickers, filing_types, num_filings)
                if result.get("success"):
                    st.success("Filings downloaded successfully!")
                    st.json(result.get("results", {}))
                else:
                    st.error(f"Download failed: {result.get('error', 'Unknown error')}")

        st.markdown("---")

        st.markdown("#### Ingest Filings")
        use_sections = st.checkbox("Extract sections", value=True)

        if st.button("Ingest to Vector Store", type="primary"):
            with st.spinner("Ingesting filings..."):
                result = ingest_filings(use_sections)
                if result.get("success"):
                    st.success(f"✅ {result.get('message')}")
                    st.info(f"Total chunks: {result.get('total_chunks')}")
                else:
                    st.error(f"Ingestion failed: {result.get('message')}")

        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown(
            """
        This tool uses:
        - **LLM**: GPT-4o-mini
        - **Embeddings**: text-embedding-3-large
        - **Vector DB**: Redis
        - **Framework**: LangChain
        """
        )

    # Main content area
    tab1, tab2 = st.tabs(["💬 Query", "ℹ️ Examples"])

    with tab1:
        st.markdown("### Ask Questions About SEC Filings")

        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask a question about SEC filings..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})

            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)

            # Get response from backend
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = query_backend(prompt)

                    if response.get("success"):
                        answer = response.get("answer", "No answer received")
                        st.markdown(answer)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )
                    else:
                        error_msg = response.get("answer", "Unknown error")
                        st.error(error_msg)

        # Clear chat button
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    with tab2:
        st.markdown("### Example Questions")

        examples = [
            "What are Tesla's main revenue sources?",
            "Compare the risk factors mentioned by Tesla, Nvidia, and Netflix",
            "What is Nvidia's AI strategy according to their latest 10-K?",
            "How has Netflix's subscriber count changed over the last year?",
            "What are the key differences in the business models of Tesla, Nvidia, and Netflix?",
            "What are Tesla's main challenges according to their risk factors?",
        ]

        for example in examples:
            if st.button(example, key=example):
                # Add to chat
                st.session_state.messages.append({"role": "user", "content": example})
                response = query_backend(example)
                if response.get("success"):
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response.get("answer")}
                    )
                st.rerun()


if __name__ == "__main__":
    main()
