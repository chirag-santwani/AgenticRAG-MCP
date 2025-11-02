from typing import List, Dict, Any, Optional
import tiktoken
import logging
from openai import OpenAI
from backend.config.settings import settings
from backend.data_pipeline.prompts import (
    format_proposition_extraction_prompt,
    format_chunk_determination_prompt,
    format_chunk_summary_prompt,
    PROMPT_CONFIG,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


class PropositionExtractor:
    """Extract atomic propositions from SEC filing text using GPT-4o-mini."""

    def __init__(self, client: Optional[OpenAI] = None, model: str = "gpt-4o-mini"):
        """
        Initialize PropositionExtractor.

        Args:
            client: OpenAI client instance
            model: Model to use for extraction
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def extract_propositions(self, text: str, context: Optional[str] = None) -> List[str]:
        """
        Extract atomic propositions from SEC filing text.

        Args:
            text: Text to extract propositions from
            context: Optional context (e.g., section name, filing type)

        Returns:
            List of propositions (factual statements)
        """
        if not text or not text.strip():
            logger.warning("Empty text provided to extract_propositions")
            return []

        # Truncate if text is too long (max ~6000 tokens for input)
        tokens = self.encoding.encode(text)
        if len(tokens) > 6000:
            logger.info(f"Truncating text from {len(tokens)} to 6000 tokens")
            text = self.encoding.decode(tokens[:6000])

        # Use optimized prompts from prompts.py
        prompts = format_proposition_extraction_prompt(text, context, use_short=False)

        try:
            config = PROMPT_CONFIG["proposition_extraction"]
            response = self.client.chat.completions.create(
                model=config["model"],
                messages=[
                    {"role": "system", "content": prompts["system"]},
                    {"role": "user", "content": prompts["user"]},
                ],
                temperature=config["temperature"],
                max_tokens=config["max_tokens"],
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content

            # Parse the JSON response
            import json
            try:
                # Try to parse as JSON object first
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    # Look for common keys that might contain the array
                    for key in ['propositions', 'items', 'statements', 'facts', 'data']:
                        if key in parsed and isinstance(parsed[key], list):
                            propositions = parsed[key]
                            break
                    else:
                        # If no known key, take the first list value
                        for value in parsed.values():
                            if isinstance(value, list):
                                propositions = value
                                break
                        else:
                            logger.error(f"No list found in JSON object: {parsed}")
                            return []
                elif isinstance(parsed, list):
                    propositions = parsed
                else:
                    logger.error(f"Unexpected JSON structure: {type(parsed)}")
                    return []

            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON response: {e}\nContent: {content}")
                return []

            # Filter out empty propositions
            propositions = [p.strip() for p in propositions if p and p.strip()]

            logger.info(f"Extracted {len(propositions)} propositions from text")
            return propositions

        except Exception as e:
            logger.error(f"Error extracting propositions: {e}")
            return []


class AgenticChunker:
    """
    Intelligent chunker that uses GPT-4o-mini to create semantically coherent chunks
    from propositions extracted from SEC filings.
    """

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        model: str = "gpt-4o-mini",
        max_chunk_size: int = 1000,
        min_chunk_size: int = 200,
    ):
        """
        Initialize AgenticChunker.

        Args:
            client: OpenAI client instance
            model: Model to use for chunking decisions
            max_chunk_size: Maximum tokens per chunk
            min_chunk_size: Minimum tokens before considering new chunk
        """
        self.client = client or OpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.encoding = tiktoken.get_encoding("cl100k_base")

        # Current chunk being built
        self.current_chunk: List[str] = []
        self.chunks: List[Dict[str, Any]] = []

        # Metadata for current processing
        self.current_metadata: Dict[str, Any] = {}

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))

    def get_chunk_text(self, propositions: List[str]) -> str:
        """Combine propositions into chunk text."""
        return " ".join(propositions)

    def determine_chunk_placement(
        self, proposition: str, current_chunk: List[str]
    ) -> bool:
        """
        Determine if a proposition should be added to current chunk or start new chunk.

        Args:
            proposition: New proposition to evaluate
            current_chunk: Current chunk propositions

        Returns:
            True if proposition should be added to current chunk, False if new chunk needed
        """
        if not current_chunk:
            return True

        # Check token count first
        current_text = self.get_chunk_text(current_chunk)
        combined_text = current_text + " " + proposition

        token_count = self.count_tokens(combined_text)

        # If adding would exceed max size, definitely need new chunk
        if token_count > self.max_chunk_size:
            logger.info(f"Token limit exceeded ({token_count} > {self.max_chunk_size}), starting new chunk")
            return False

        # If below min size, keep adding
        if token_count < self.min_chunk_size:
            return True

        # In the middle range - use AI to decide based on semantic coherence
        try:
            chunk_summary = current_text[:500] + ("..." if len(current_text) > 500 else "")

            # Use optimized prompts from prompts.py
            prompts = format_chunk_determination_prompt(
                current_chunk=chunk_summary,
                new_proposition=proposition,
                token_count=token_count,
                proposition_count=len(current_chunk),
                use_short=False
            )

            config = PROMPT_CONFIG["chunk_determination"]
            response = self.client.chat.completions.create(
                model=config["model"],
                messages=[
                    {"role": "system", "content": prompts["system"]},
                    {"role": "user", "content": prompts["user"]},
                ],
                temperature=config["temperature"],
                max_tokens=config["max_tokens"],
                response_format={"type": "json_object"},
            )

            import json
            result = json.loads(response.choices[0].message.content)
            decision = result.get("belongs_to_current_chunk", True)
            reason = result.get("reason", "")

            logger.debug(f"Chunk placement decision: {decision} - {reason}")
            return decision

        except Exception as e:
            logger.error(f"Error in chunk placement decision: {e}")
            # Default to adding if within size limits
            return True

    def add_propositions(
        self, propositions: List[str], metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add propositions and intelligently group them into chunks.

        Args:
            propositions: List of propositions to add
            metadata: Metadata to attach to chunks
        """
        if metadata:
            self.current_metadata.update(metadata)

        for idx, proposition in enumerate(propositions):
            if idx % 10 == 0 and idx > 0:
                logger.info(f"Processing proposition {idx}/{len(propositions)}")

            # Determine if proposition fits current chunk
            should_add_to_current = self.determine_chunk_placement(
                proposition, self.current_chunk
            )

            if should_add_to_current:
                self.current_chunk.append(proposition)
            else:
                # Finalize current chunk and start new one
                if self.current_chunk:
                    self._finalize_current_chunk()
                self.current_chunk = [proposition]

        # Don't finalize here - let caller do it with finalize_chunks()

    def _finalize_current_chunk(self):
        """Finalize the current chunk and add it to chunks list."""
        if not self.current_chunk:
            return

        chunk_text = self.get_chunk_text(self.current_chunk)
        token_count = self.count_tokens(chunk_text)

        chunk_data = self.create_chunk_with_metadata(
            self.current_chunk, self.current_metadata
        )
        chunk_data.update({
            "chunk_index": len(self.chunks),
            "proposition_count": len(self.current_chunk),
            "token_count": token_count,
        })

        self.chunks.append(chunk_data)
        logger.info(f"Finalized chunk {len(self.chunks)} with {len(self.current_chunk)} propositions ({token_count} tokens)")

    def generate_chunk_summary(
        self,
        chunk_text: str,
        filing_type: str = "Unknown",
        company: str = "Unknown",
        section: str = "Unknown",
        proposition_count: int = 0
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive summary for a chunk using GPT-4o-mini.

        Args:
            chunk_text: Text of the chunk
            filing_type: Type of filing (10-K, 10-Q, 8-K)
            company: Company ticker or name
            section: Section of the filing
            proposition_count: Number of propositions in chunk

        Returns:
            Dictionary with summary metadata
        """
        try:
            # Use optimized prompts from prompts.py
            prompts = format_chunk_summary_prompt(
                chunk_text=chunk_text,
                filing_type=filing_type,
                company=company,
                section=section,
                proposition_count=proposition_count,
                use_short=False
            )

            config = PROMPT_CONFIG["chunk_summary"]
            response = self.client.chat.completions.create(
                model=config["model"],
                messages=[
                    {"role": "system", "content": prompts["system"]},
                    {"role": "user", "content": prompts["user"]},
                ],
                temperature=config["temperature"],
                max_tokens=config["max_tokens"],
                response_format={"type": "json_object"},
            )

            import json
            summary = json.loads(response.choices[0].message.content)

            logger.info(f"Generated summary for chunk: {summary.get('main_topic', 'Unknown')}")
            return summary

        except Exception as e:
            logger.error(f"Error generating chunk summary: {e}")
            return {
                "main_topic": "Summary generation failed",
                "key_metrics": [],
                "filing_section": section,
                "relevance_tags": [],
                "time_period": "Unknown",
                "business_segments": [],
                "search_summary": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
            }

    def create_chunk_with_metadata(
        self,
        propositions: List[str],
        metadata: Dict[str, Any],
        generate_summary: bool = False
    ) -> Dict[str, Any]:
        """
        Create a chunk dictionary with SEC-specific metadata.

        Args:
            propositions: List of propositions in chunk
            metadata: Metadata to include
            generate_summary: Whether to generate AI summary for chunk

        Returns:
            Chunk dictionary with text and metadata
        """
        chunk_text = self.get_chunk_text(propositions)

        chunk = {
            "text": chunk_text,
            "propositions": propositions,
            "metadata": metadata.copy(),
        }

        # Optionally generate summary
        if generate_summary:
            summary = self.generate_chunk_summary(
                chunk_text=chunk_text,
                filing_type=metadata.get("filing_type", "Unknown"),
                company=metadata.get("company", "Unknown"),
                section=metadata.get("section", "Unknown"),
                proposition_count=len(propositions)
            )
            chunk["summary"] = summary

        return chunk

    def finalize_chunks(self) -> List[Dict[str, Any]]:
        """
        Finalize any remaining chunks and return all chunks.

        Returns:
            List of all chunks with metadata
        """
        # Finalize any remaining chunk
        if self.current_chunk:
            self._finalize_current_chunk()

        # Add total_chunks to all chunks
        total = len(self.chunks)
        for chunk in self.chunks:
            chunk["total_chunks"] = total

        logger.info(f"Finalized {total} total chunks")
        return self.chunks

    def get_chunks(self) -> List[Dict[str, Any]]:
        """
        Get current chunks without finalizing.

        Returns:
            List of chunks created so far
        """
        return self.chunks

    def reset(self):
        """Reset chunker state for processing new document."""
        self.current_chunk = []
        self.chunks = []
        self.current_metadata = {}
        logger.info("Chunker state reset")

    def process_document(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Process a complete document: extract propositions and create chunks.

        Args:
            text: Document text
            metadata: Metadata for the document
            context: Context information (section, filing type, etc.)

        Returns:
            List of chunks
        """
        self.reset()

        # Extract propositions
        logger.info(f"Extracting propositions from document (context: {context})")
        extractor = PropositionExtractor(client=self.client, model=self.model)
        propositions = extractor.extract_propositions(text, context)

        if not propositions:
            logger.warning("No propositions extracted from document")
            return []

        # Create chunks from propositions
        logger.info(f"Creating chunks from {len(propositions)} propositions")
        self.add_propositions(propositions, metadata)

        return self.finalize_chunks()


# Example usage
if __name__ == "__main__":
    # Test with sample SEC filing text
    sample_text = """
    Tesla, Inc. reported total revenue of $96.8 billion for fiscal year 2023,
    representing a 19% increase from fiscal year 2022. Automotive revenue was
    $82.4 billion. Energy generation and storage revenue was $6.0 billion.
    The company delivered 1.81 million vehicles in 2023. Gross margin for
    automotive was 18.2%. The company faces risks related to supply chain
    disruptions and raw material costs. Competition in the electric vehicle
    market is intensifying. Regulatory requirements continue to evolve.
    """

    # Test PropositionExtractor
    print("="*60)
    print("Testing PropositionExtractor")
    print("="*60)
    extractor = PropositionExtractor()
    propositions = extractor.extract_propositions(
        sample_text,
        context="10-K: Management Discussion & Analysis"
    )
    print(f"\nExtracted {len(propositions)} propositions:")
    for i, prop in enumerate(propositions, 1):
        print(f"{i}. {prop}")

    # Test AgenticChunker
    print("\n" + "="*60)
    print("Testing AgenticChunker")
    print("="*60)
    chunker = AgenticChunker(max_chunk_size=500, min_chunk_size=100)
    chunks = chunker.process_document(
        sample_text,
        metadata={
            "company": "TSLA",
            "filing_type": "10-K",
            "section": "MD&A"
        },
        context="10-K: Management Discussion & Analysis"
    )

    print(f"\nCreated {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i}:")
        print(f"  Propositions: {chunk['proposition_count']}")
        print(f"  Tokens: {chunk['token_count']}")
        print(f"  Preview: {chunk['text'][:150]}...")

    # Test traditional TextChunker for comparison
    print("\n" + "="*60)
    print("Testing Traditional TextChunker (for comparison)")
    print("="*60)
    text_chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    traditional_chunks = text_chunker.chunk_text(
        sample_text,
        metadata={"company": "TSLA", "filing_type": "10-K"}
    )
    print(f"\nTraditional chunker created {len(traditional_chunks)} chunks")
    print(f"First chunk token count: {traditional_chunks[0]['token_count']}")
    print(f"First chunk preview: {traditional_chunks[0]['text'][:100]}...")
