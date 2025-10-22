from typing import List, Dict, Any
from openai import OpenAI
from backend.config.settings import settings


class Embedder:
    """Generate embeddings for text using OpenAI API."""

    def __init__(self):
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        try:
            response = self.client.embeddings.create(
                model=self.model, input=text, dimensions=self.dimensions
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return []

    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch

        Returns:
            List of embedding vectors
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = self.client.embeddings.create(
                    model=self.model, input=batch, dimensions=self.dimensions
                )
                embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(embeddings)
                print(f"Processed batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")
            except Exception as e:
                print(f"Error processing batch {i // batch_size + 1}: {e}")
                # Add empty embeddings for failed batch
                all_embeddings.extend([[] for _ in range(len(batch))])

        return all_embeddings

    def embed_chunks(
        self, chunks: List[Dict[str, Any]], batch_size: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for text chunks.

        Args:
            chunks: List of chunk dictionaries with 'text' field
            batch_size: Number of chunks to process in each batch

        Returns:
            List of chunks with added 'embedding' field
        """
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embed_batch(texts, batch_size)

        # Add embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        return chunks


# Example usage
if __name__ == "__main__":
    embedder = Embedder()

    # Test single embedding
    text = "This is a sample text for testing embeddings."
    embedding = embedder.embed_text(text)
    print(f"Embedding dimension: {len(embedding)}")

    # Test batch embeddings
    texts = ["First text", "Second text", "Third text"]
    embeddings = embedder.embed_batch(texts)
    print(f"Generated {len(embeddings)} embeddings")
