from typing import List, Dict, Any
import tiktoken
from backend.config.settings import settings


class TextChunker:
    """Chunk text into smaller pieces with overlap for better context preservation."""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        encoding_name: str = "cl100k_base",
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text."""
        return len(self.encoding.encode(text))

    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Chunk text into smaller pieces with overlap.

        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of dictionaries containing chunks and metadata
        """
        if not text:
            return []

        # Encode the text
        tokens = self.encoding.encode(text)
        chunks = []

        # If text is shorter than chunk_size, return as single chunk
        if len(tokens) <= self.chunk_size:
            chunk_text = self.encoding.decode(tokens)
            chunk_data = {
                "text": chunk_text,
                "chunk_index": 0,
                "total_chunks": 1,
                "token_count": len(tokens),
            }
            if metadata:
                chunk_data.update(metadata)
            return [chunk_data]

        # Create overlapping chunks
        chunk_index = 0
        start = 0

        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            chunk_data = {
                "text": chunk_text,
                "chunk_index": chunk_index,
                "token_count": len(chunk_tokens),
            }

            if metadata:
                chunk_data.update(metadata)

            chunks.append(chunk_data)

            # Move start position with overlap
            start += self.chunk_size - self.chunk_overlap
            chunk_index += 1

        # Add total_chunks to all chunks
        for chunk in chunks:
            chunk["total_chunks"] = len(chunks)

        return chunks

    def chunk_by_sections(
        self, sections: Dict[str, str], metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunk multiple sections separately while maintaining section context.

        Args:
            sections: Dictionary of section_name -> text
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of chunks with section information
        """
        all_chunks = []

        for section_name, section_text in sections.items():
            section_metadata = {"section": section_name}
            if metadata:
                section_metadata.update(metadata)

            section_chunks = self.chunk_text(section_text, section_metadata)
            all_chunks.extend(section_chunks)

        return all_chunks

    def chunk_documents(
        self, documents: List[Dict[str, Any]], use_sections: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Chunk multiple documents.

        Args:
            documents: List of parsed documents
            use_sections: Whether to chunk by sections or use full text

        Returns:
            List of all chunks from all documents
        """
        all_chunks = []

        for doc in documents:
            metadata = {
                "file_path": doc.get("file_path", ""),
                "file_name": doc.get("file_name", ""),
            }

            if use_sections and "sections" in doc and doc["sections"]:
                chunks = self.chunk_by_sections(doc["sections"], metadata)
            elif "full_text" in doc:
                chunks = self.chunk_text(doc["full_text"], metadata)
            else:
                continue

            all_chunks.extend(chunks)

        return all_chunks


# Example usage
if __name__ == "__main__":
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)

    sample_text = "This is a sample text. " * 200
    chunks = chunker.chunk_text(
        sample_text, metadata={"company": "TSLA", "filing_type": "10-K"}
    )

    print(f"Created {len(chunks)} chunks")
    print(f"First chunk token count: {chunks[0]['token_count']}")
    print(f"First chunk preview: {chunks[0]['text'][:100]}...")
