from typing import Dict, List, Optional, Tuple
from pathlib import Path
from bs4 import BeautifulSoup, Tag
import re
import html2text
import pandas as pd
from io import StringIO


class SECFilingParser:
    """Parse SEC filings and extract relevant sections with enhanced features."""

    def __init__(self):
        # Comprehensive section patterns for different filing types
        self.section_patterns = {
            # 10-K Sections
            "business": r"item\s*1[^a-z\d]*business",
            "risk_factors": r"item\s*1a[^a-z]*risk\s*factors",
            "unresolved_staff_comments": r"item\s*1b[^a-z]*unresolved\s*staff\s*comments",
            "properties": r"item\s*2[^a-z]*properties",
            "legal_proceedings": r"item\s*3[^a-z]*legal\s*proceedings",
            "mine_safety": r"item\s*4[^a-z]*mine\s*safety",
            "market_for_stock": r"item\s*5[^a-z]*market\s*for.*stock",
            "selected_financial_data": r"item\s*6[^a-z]*selected\s*financial\s*data",
            "management_discussion": r"item\s*7[^a-z]*management.*discussion|md&a",
            "financial_statements": r"item\s*8[^a-z]*financial\s*statements",
            "changes_in_accounting": r"item\s*9[^a-z]*changes.*accounting",
            "controls_and_procedures": r"item\s*9a[^a-z]*controls\s*and\s*procedures",
            "directors_and_officers": r"item\s*10[^a-z]*directors.*officers",
            "executive_compensation": r"item\s*11[^a-z]*executive\s*compensation",
            "security_ownership": r"item\s*12[^a-z]*security\s*ownership",
            "certain_relationships": r"item\s*13[^a-z]*certain\s*relationships",
            "principal_accountant": r"item\s*14[^a-z]*principal.*accountant",
            # 10-Q Sections
            "financial_information": r"part\s*i[^a-z]*financial\s*information",
            "other_information": r"part\s*ii[^a-z]*other\s*information",
            # 8-K Sections
            "results_of_operations": r"item\s*2\.02|results\s*of\s*operations",
            "material_events": r"item\s*8\.01|other\s*events",
        }

        # Initialize html2text converter for better text extraction
        self.html_converter = html2text.HTML2Text()
        self.html_converter.ignore_links = False
        self.html_converter.ignore_images = True
        self.html_converter.ignore_emphasis = False
        self.html_converter.body_width = 0  # Don't wrap lines

    def extract_tables(self, soup: BeautifulSoup) -> List[Dict[str, any]]:
        """
        Extract all tables from the HTML document.

        Args:
            soup: BeautifulSoup object of the HTML

        Returns:
            List of dictionaries containing table data and metadata
        """
        tables = []
        for idx, table in enumerate(soup.find_all("table")):
            try:
                # Try to convert table to DataFrame using StringIO
                df = pd.read_html(StringIO(str(table)))[0]

                # Get table caption or title if available
                caption = None
                if table.find_previous(["h1", "h2", "h3", "h4", "p"]):
                    prev_elem = table.find_previous(["h1", "h2", "h3", "h4", "p"])
                    caption = prev_elem.get_text(strip=True)[:200]

                tables.append({
                    "table_id": idx,
                    "caption": caption,
                    "dataframe": df,
                    "html": str(table),
                    "text": df.to_string() if not df.empty else "",
                    "row_count": len(df),
                    "col_count": len(df.columns) if not df.empty else 0,
                })
            except Exception as e:
                # If pandas fails, extract as text
                table_text = table.get_text(separator=" | ", strip=True)
                tables.append({
                    "table_id": idx,
                    "caption": None,
                    "text": table_text,
                    "html": str(table),
                    "error": str(e),
                })

        return tables

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.

        Args:
            text: Raw text to clean

        Returns:
            Cleaned and normalized text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove multiple newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)

        # Remove page headers/footers patterns
        text = re.sub(r'Table of Contents', '', text, flags=re.IGNORECASE)

        # Remove excessive dashes and underscores
        text = re.sub(r'[-_]{3,}', '', text)

        # Fix common encoding issues
        text = text.replace('\xa0', ' ')  # Non-breaking space
        text = text.replace('\u200b', '')  # Zero-width space

        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")

        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def extract_section_headers(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """
        Extract all section headers from the document.

        Args:
            soup: BeautifulSoup object

        Returns:
            List of headers with their text and level
        """
        headers = []
        for tag_name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            for header in soup.find_all(tag_name):
                header_text = header.get_text(strip=True)
                if header_text:
                    headers.append({
                        'level': int(tag_name[1]),
                        'text': header_text,
                        'tag': tag_name,
                    })

        # Also look for bold/strong text that might be headers
        for bold in soup.find_all(['b', 'strong']):
            text = bold.get_text(strip=True)
            # Check if it looks like a header (short text, potentially item number)
            if text and len(text) < 200 and re.search(r'item\s+\d+|part\s+[ivx]+', text, re.IGNORECASE):
                headers.append({
                    'level': 0,  # Unknown level
                    'text': text,
                    'tag': 'bold',
                })

        return headers

    def parse_html_filing(self, file_path: Path) -> Dict[str, any]:
        """
        Parse an HTML/XML SEC filing with comprehensive extraction.

        Args:
            file_path: Path to the HTML filing

        Returns:
            Dictionary with extracted content including text, tables, and metadata
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Parse with BeautifulSoup
            soup = BeautifulSoup(content, "lxml")

            # Extract metadata from path
            metadata = self.get_metadata_from_path(file_path)

            # Extract section headers before processing
            headers = self.extract_section_headers(soup)

            # Extract tables before removing them
            tables = self.extract_tables(soup)

            # Remove script, style, and table elements for text extraction
            for element in soup(["script", "style"]):
                element.decompose()

            # Get text using html2text for better formatting preservation
            markdown_text = self.html_converter.handle(str(soup))

            # Also get plain text
            plain_text = soup.get_text(separator="\n")

            # Clean the text
            cleaned_text = self.clean_text(plain_text)

            return {
                "full_text": cleaned_text,
                "markdown_text": markdown_text,
                "tables": tables,
                "headers": headers,
                "table_count": len(tables),
                "header_count": len(headers),
                "file_path": str(file_path),
                "file_name": file_path.name,
                "metadata": metadata,
            }
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return {
                "error": str(e),
                "file_path": str(file_path),
                "file_name": file_path.name,
            }

    def extract_sections(self, text: str, headers: List[Dict[str, str]] = None) -> Dict[str, str]:
        """
        Extract specific sections from SEC filing text using patterns and headers.

        Args:
            text: Full text of the filing
            headers: Optional list of extracted headers to help with section identification

        Returns:
            Dictionary with section names as keys and extracted text as values
        """
        sections = {}
        text_lower = text.lower()

        # First try pattern-based extraction
        for section_name, pattern in self.section_patterns.items():
            matches = list(re.finditer(pattern, text_lower, re.IGNORECASE))
            if matches:
                # Get the first match
                start_pos = matches[0].start()

                # Find the end position (next section or end of text)
                end_pos = len(text)
                for other_pattern in self.section_patterns.values():
                    if other_pattern != pattern:
                        next_matches = re.finditer(
                            other_pattern, text_lower[start_pos + 100:], re.IGNORECASE
                        )
                        for next_match in next_matches:
                            candidate_end = start_pos + 100 + next_match.start()
                            if candidate_end < end_pos:
                                end_pos = candidate_end
                            break

                # Extract and clean section text
                section_text = text[start_pos:end_pos].strip()
                section_text = self.clean_text(section_text)

                # Store section with header preserved
                sections[section_name] = {
                    'text': section_text[:100000],  # Increased limit
                    'start_pos': start_pos,
                    'end_pos': end_pos,
                    'length': len(section_text),
                }

        return sections

    def extract_sections_with_context(self, parsed_doc: Dict[str, any]) -> Dict[str, any]:
        """
        Extract sections with full context including headers and nearby tables.

        Args:
            parsed_doc: Parsed document dictionary from parse_html_filing

        Returns:
            Dictionary with enriched section information
        """
        if 'full_text' not in parsed_doc:
            return {}

        # Extract sections
        sections = self.extract_sections(
            parsed_doc['full_text'],
            parsed_doc.get('headers')
        )

        # Enrich sections with related tables
        for section_name, section_data in sections.items():
            if isinstance(section_data, dict):
                # Find tables that might belong to this section
                section_tables = []
                for table in parsed_doc.get('tables', []):
                    table_text = table.get('text', '')
                    # Simple heuristic: if table text appears in section, include it
                    if table_text and table_text[:100] in section_data.get('text', ''):
                        section_tables.append(table)

                section_data['related_tables'] = section_tables
                section_data['table_count'] = len(section_tables)

        return sections

    def parse_directory(
        self, directory: Path, extract_sections: bool = True
    ) -> List[Dict[str, any]]:
        """
        Parse all HTML files in a directory with comprehensive extraction.

        Args:
            directory: Path to directory containing filings
            extract_sections: Whether to extract specific sections

        Returns:
            List of parsed documents with full metadata
        """
        documents = []

        if not directory.exists():
            print(f"Directory {directory} does not exist")
            return documents

        html_files = list(directory.rglob("*.html"))
        print(f"Found {len(html_files)} HTML files to parse")

        for idx, html_file in enumerate(html_files):
            if idx % 10 == 0:
                print(f"Parsing file {idx + 1}/{len(html_files)}: {html_file.name}")

            parsed = self.parse_html_filing(html_file)

            if parsed and 'error' not in parsed:
                if extract_sections and "full_text" in parsed:
                    # Extract sections with context
                    sections = self.extract_sections_with_context(parsed)
                    parsed["sections"] = sections
                    parsed["section_count"] = len(sections)

                documents.append(parsed)

        print(f"Successfully parsed {len(documents)} documents")
        return documents

    def parse_filing_batch(
        self,
        ticker: str,
        filing_type: str,
        base_path: Path = Path("data/filings"),
        extract_sections: bool = True,
    ) -> List[Dict[str, any]]:
        """
        Parse all filings of a specific type for a ticker.

        Args:
            ticker: Stock ticker symbol
            filing_type: Type of filing (10-K, 10-Q, 8-K)
            base_path: Base directory for filings
            extract_sections: Whether to extract specific sections

        Returns:
            List of parsed documents
        """
        filing_path = base_path / "sec-edgar-filings" / ticker / filing_type
        print(f"\nParsing {filing_type} filings for {ticker}")
        print(f"Looking in: {filing_path}")

        if not filing_path.exists():
            print(f"Path does not exist: {filing_path}")
            return []

        return self.parse_directory(filing_path, extract_sections)

    def prepare_for_chunking(
        self,
        parsed_doc: Dict[str, any],
        use_sections: bool = True,
        include_tables: bool = False,
    ) -> List[Dict[str, any]]:
        """
        Prepare parsed document for chunking by extracting text segments with metadata.

        Args:
            parsed_doc: Parsed document from parse_html_filing
            use_sections: Whether to split by sections or use full text
            include_tables: Whether to include table text in segments

        Returns:
            List of text segments ready for chunking, each with metadata
        """
        segments = []

        # Get base metadata
        base_metadata = {
            "file_name": parsed_doc.get("file_name", ""),
            "file_path": parsed_doc.get("file_path", ""),
        }

        # Add parsed metadata if available
        if "metadata" in parsed_doc:
            base_metadata.update(parsed_doc["metadata"])

        if use_sections and "sections" in parsed_doc and parsed_doc["sections"]:
            # Process each section separately
            for section_name, section_data in parsed_doc["sections"].items():
                if isinstance(section_data, dict):
                    section_text = section_data.get("text", "")
                    if section_text:
                        segment = {
                            "text": section_text,
                            "metadata": {
                                **base_metadata,
                                "section": section_name,
                                "section_length": section_data.get("length", 0),
                            },
                            "context": f"{base_metadata.get('filing_type', 'Filing')}: {section_name}",
                        }

                        # Add table information if available
                        if include_tables and "related_tables" in section_data:
                            segment["tables"] = section_data["related_tables"]
                            segment["table_count"] = len(section_data["related_tables"])

                        segments.append(segment)
        else:
            # Use full text
            full_text = parsed_doc.get("full_text", "")
            if full_text:
                segment = {
                    "text": full_text,
                    "metadata": {
                        **base_metadata,
                        "section": "full_document",
                    },
                    "context": f"{base_metadata.get('filing_type', 'Filing')}: Full Document",
                }

                if include_tables and "tables" in parsed_doc:
                    segment["tables"] = parsed_doc["tables"]
                    segment["table_count"] = len(parsed_doc["tables"])

                segments.append(segment)

        return segments

    def chunk_parsed_documents(
        self,
        parsed_docs: List[Dict[str, any]],
        chunker,
        use_sections: bool = True,
        generate_summaries: bool = False,
    ) -> List[Dict[str, any]]:
        """
        Chunk parsed documents using an AgenticChunker.

        Args:
            parsed_docs: List of parsed documents
            chunker: AgenticChunker instance
            use_sections: Whether to chunk by sections
            generate_summaries: Whether to generate AI summaries for chunks

        Returns:
            List of all chunks from all documents
        """
        all_chunks = []

        for doc_idx, doc in enumerate(parsed_docs):
            print(f"\nChunking document {doc_idx + 1}/{len(parsed_docs)}: {doc.get('file_name', 'Unknown')}")

            # Prepare segments for chunking
            segments = self.prepare_for_chunking(doc, use_sections=use_sections)

            print(f"  Found {len(segments)} segments to chunk")

            # Process each segment
            for seg_idx, segment in enumerate(segments):
                print(f"  Processing segment {seg_idx + 1}/{len(segments)}: {segment.get('metadata', {}).get('section', 'Unknown')}")

                # Chunk the segment
                chunks = chunker.process_document(
                    text=segment["text"],
                    metadata=segment["metadata"],
                    context=segment.get("context", ""),
                )

                # Optionally generate summaries
                if generate_summaries and chunks:
                    for chunk in chunks:
                        if "summary" not in chunk:
                            summary = chunker.generate_chunk_summary(
                                chunk_text=chunk["text"],
                                filing_type=chunk.get("metadata", {}).get("filing_type", "Unknown"),
                                company=chunk.get("metadata", {}).get("ticker", "Unknown"),
                                section=chunk.get("metadata", {}).get("section", "Unknown"),
                                proposition_count=chunk.get("proposition_count", 0),
                            )
                            chunk["summary"] = summary

                print(f"    Created {len(chunks)} chunks")
                all_chunks.extend(chunks)

        print(f"\n{'='*60}")
        print(f"Total chunks created: {len(all_chunks)}")
        print(f"{'='*60}")

        return all_chunks

    def get_metadata_from_path(self, file_path: Path) -> Dict[str, str]:
        """
        Extract metadata from file path.

        Args:
            file_path: Path to the filing

        Returns:
            Dictionary with metadata
        """
        parts = file_path.parts
        metadata = {}

        # Typical structure: data/filings/sec-edgar-filings/TICKER/FILING_TYPE/...
        if "sec-edgar-filings" in parts:
            idx = parts.index("sec-edgar-filings")
            if len(parts) > idx + 2:
                metadata["ticker"] = parts[idx + 1]
                metadata["filing_type"] = parts[idx + 2]

        metadata["file_name"] = file_path.name
        return metadata


# Example usage
if __name__ == "__main__":
    parser = SECFilingParser()

    # Parse all Tesla filings
    ticker = "TSLA"

    # Parse 10-K filings
    ten_k_docs = parser.parse_filing_batch(ticker, "10-K")
    print(f"\n{'='*60}")
    print(f"Parsed {len(ten_k_docs)} 10-K documents for {ticker}")
    if ten_k_docs:
        doc = ten_k_docs[0]
        print(f"\nSample document structure:")
        print(f"  - File: {doc.get('file_name')}")
        print(f"  - Text length: {len(doc.get('full_text', ''))} chars")
        print(f"  - Tables found: {doc.get('table_count', 0)}")
        print(f"  - Headers found: {doc.get('header_count', 0)}")
        print(f"  - Sections found: {doc.get('section_count', 0)}")

        if doc.get('sections'):
            print(f"\n  Sections extracted:")
            for section_name, section_data in list(doc['sections'].items())[:5]:
                if isinstance(section_data, dict):
                    print(f"    - {section_name}: {section_data.get('length', 0)} chars")

        if doc.get('tables'):
            print(f"\n  Sample tables:")
            for table in doc['tables'][:3]:
                print(f"    - Table {table.get('table_id')}: {table.get('row_count', 0)} rows, {table.get('col_count', 0)} cols")
                if table.get('caption'):
                    print(f"      Caption: {table['caption'][:80]}...")

        # Demonstrate integration with chunker
        print(f"\n{'='*60}")
        print("INTEGRATION WITH AGENTIC CHUNKER")
        print(f"{'='*60}")

        # Prepare document for chunking
        segments = parser.prepare_for_chunking(doc, use_sections=True)
        print(f"\nPrepared {len(segments)} segments for chunking")

        if segments:
            sample_segment = segments[0]
            print(f"\nSample segment:")
            print(f"  Section: {sample_segment.get('metadata', {}).get('section', 'Unknown')}")
            print(f"  Text length: {len(sample_segment.get('text', ''))} chars")
            print(f"  Context: {sample_segment.get('context', 'Unknown')}")
            print(f"  Metadata keys: {list(sample_segment.get('metadata', {}).keys())}")

        # Show how to use with AgenticChunker (commented out to avoid API calls)
        print(f"\n{'='*60}")
        print("TO CHUNK WITH AGENTIC CHUNKER:")
        print(f"{'='*60}")
        print("""
from backend.data_pipeline.chunker import AgenticChunker

# Create chunker
chunker = AgenticChunker(max_chunk_size=1000, min_chunk_size=200)

# Chunk the parsed documents
chunks = parser.chunk_parsed_documents(
    parsed_docs=ten_k_docs,
    chunker=chunker,
    use_sections=True,
    generate_summaries=False  # Set True for AI-generated summaries
)

# Each chunk contains:
# - text: Combined proposition text
# - propositions: List of individual propositions
# - metadata: Filing information (ticker, filing_type, section, etc.)
# - token_count: Number of tokens
# - proposition_count: Number of propositions
# - summary: AI-generated summary (if generate_summaries=True)
        """)

    # Parse 10-Q filings
    ten_q_docs = parser.parse_filing_batch(ticker, "10-Q")
    print(f"\n{'='*60}")
    print(f"Parsed {len(ten_q_docs)} 10-Q documents for {ticker}")

    # Parse 8-K filings
    eight_k_docs = parser.parse_filing_batch(ticker, "8-K")
    print(f"\n{'='*60}")
    print(f"Parsed {len(eight_k_docs)} 8-K documents for {ticker}")

    print(f"\n{'='*60}")
    print(f"Total documents parsed: {len(ten_k_docs) + len(ten_q_docs) + len(eight_k_docs)}")
