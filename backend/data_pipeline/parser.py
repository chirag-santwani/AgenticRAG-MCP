from typing import Dict, List, Optional
from pathlib import Path
from bs4 import BeautifulSoup
import re


class SECFilingParser:
    """Parse SEC filings and extract relevant sections."""

    def __init__(self):
        self.section_patterns = {
            "business": r"item\s*1[^a-z]*business",
            "risk_factors": r"item\s*1a[^a-z]*risk\s*factors",
            "management_discussion": r"item\s*7[^a-z]*management",
            "financial_statements": r"item\s*8[^a-z]*financial\s*statements",
        }

    def parse_html_filing(self, file_path: Path) -> Dict[str, str]:
        """
        Parse an HTML SEC filing.

        Args:
            file_path: Path to the HTML filing

        Returns:
            Dictionary with extracted content
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            soup = BeautifulSoup(content, "lxml")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text
            text = soup.get_text()

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = "\n".join(chunk for chunk in chunks if chunk)

            return {
                "full_text": text,
                "file_path": str(file_path),
                "file_name": file_path.name,
            }
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return {}

    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract specific sections from SEC filing text.

        Args:
            text: Full text of the filing

        Returns:
            Dictionary with section names as keys and extracted text as values
        """
        sections = {}
        text_lower = text.lower()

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
                            other_pattern, text_lower[start_pos + 100 :], re.IGNORECASE
                        )
                        for next_match in next_matches:
                            candidate_end = start_pos + 100 + next_match.start()
                            if candidate_end < end_pos:
                                end_pos = candidate_end
                            break

                section_text = text[start_pos:end_pos].strip()
                sections[section_name] = section_text[:50000]  # Limit section size

        return sections

    def parse_directory(
        self, directory: Path, extract_sections: bool = True
    ) -> List[Dict[str, str]]:
        """
        Parse all HTML files in a directory.

        Args:
            directory: Path to directory containing filings
            extract_sections: Whether to extract specific sections

        Returns:
            List of parsed documents
        """
        documents = []

        if not directory.exists():
            print(f"Directory {directory} does not exist")
            return documents

        for html_file in directory.rglob("*.html"):
            parsed = self.parse_html_filing(html_file)
            if parsed:
                if extract_sections and "full_text" in parsed:
                    sections = self.extract_sections(parsed["full_text"])
                    parsed["sections"] = sections
                documents.append(parsed)

        return documents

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
    documents = parser.parse_directory(Path("data/filings"))
    print(f"Parsed {len(documents)} documents")
    if documents:
        print(f"First document keys: {documents[0].keys()}")
