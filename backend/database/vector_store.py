from typing import List, Dict, Any, Optional
import numpy as np
from redis.commands.search.field import VectorField, TextField, NumericField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from backend.database.redis_client import redis_client
from backend.config.settings import settings


class VectorStore:
    """Vector store implementation using Redis."""

    def __init__(self, index_name: str = "sec_filings_idx"):
        self.index_name = index_name
        self.client = redis_client.get_client()
        self.vector_dim = settings.embedding_dimensions

    def create_index(self, distance_metric: str = "COSINE") -> bool:
        """Create a vector search index in Redis."""
        try:
            # Check if index already exists
            try:
                self.client.ft(self.index_name).info()
                print(f"Index {self.index_name} already exists")
                return True
            except Exception:
                pass

            # Define schema
            schema = (
                VectorField(
                    "embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.vector_dim,
                        "DISTANCE_METRIC": distance_metric,
                    },
                ),
                TextField("text"),
                TextField("company"),
                TextField("filing_type"),
                TextField("filing_date"),
                TextField("document_id"),
                NumericField("chunk_index"),
            )

            # Create index
            self.client.ft(self.index_name).create_index(
                fields=schema,
                definition=IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH),
            )
            print(f"Index {self.index_name} created successfully")
            return True
        except Exception as e:
            print(f"Error creating index: {e}")
            return False

    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
    ) -> bool:
        """Add documents with embeddings to the vector store."""
        try:
            pipeline = self.client.pipeline()
            for idx, (text, embedding, metadata) in enumerate(
                zip(texts, embeddings, metadatas)
            ):
                doc_id = f"doc:{metadata.get('document_id', idx)}:{metadata.get('chunk_index', idx)}"

                # Convert embedding to bytes
                embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()

                # Store document
                pipeline.hset(
                    doc_id,
                    mapping={
                        "text": text,
                        "embedding": embedding_bytes,
                        "company": metadata.get("company", ""),
                        "filing_type": metadata.get("filing_type", ""),
                        "filing_date": metadata.get("filing_date", ""),
                        "document_id": metadata.get("document_id", ""),
                        "chunk_index": metadata.get("chunk_index", 0),
                    },
                )
            pipeline.execute()
            return True
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar documents using vector similarity."""
        try:
            # Convert query embedding to bytes
            query_bytes = np.array(query_embedding, dtype=np.float32).tobytes()

            # Build query
            base_query = f"*=>[KNN {top_k} @embedding $vector AS score]"

            # Add filters if provided
            if filters:
                filter_parts = []
                for key, value in filters.items():
                    filter_parts.append(f"@{key}:{value}")
                if filter_parts:
                    base_query = "(" + " ".join(filter_parts) + ")=>[KNN " + str(top_k) + " @embedding $vector AS score]"

            query = (
                Query(base_query)
                .return_fields("text", "company", "filing_type", "filing_date", "document_id", "chunk_index", "score")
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
                formatted_results.append(
                    {
                        "text": doc.text,
                        "company": doc.company,
                        "filing_type": doc.filing_type,
                        "filing_date": doc.filing_date,
                        "document_id": doc.document_id,
                        "chunk_index": doc.chunk_index,
                        "score": doc.score,
                    }
                )
            return formatted_results
        except Exception as e:
            print(f"Error searching: {e}")
            return []

    def delete_index(self) -> bool:
        """Delete the vector search index."""
        try:
            self.client.ft(self.index_name).dropindex(delete_documents=True)
            return True
        except Exception as e:
            print(f"Error deleting index: {e}")
            return False


# Global vector store instance
vector_store = VectorStore()
