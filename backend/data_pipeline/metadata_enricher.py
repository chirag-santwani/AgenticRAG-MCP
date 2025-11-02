"""
Metadata enricher for SEC filing chunks.

This module adds rich metadata to chunks for better search and retrieval:
- Financial entity extraction (monetary values, percentages, ratios)
- Temporal information (dates, quarters, fiscal years)
- Company/ticker identification
- Chunk classification
- Semantic tagging
- Sentiment analysis for risk content
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from datetime import datetime
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class FinancialEntity:
    """Represents an extracted financial entity."""
    value: str
    entity_type: str  # monetary, percentage, ratio, quantity
    normalized_value: Optional[float] = None
    currency: Optional[str] = None
    context: Optional[str] = None


@dataclass
class TemporalEntity:
    """Represents a temporal reference."""
    text: str
    entity_type: str  # date, quarter, fiscal_year, period
    year: Optional[int] = None
    quarter: Optional[int] = None
    normalized: Optional[str] = None


class ChunkMetadataEnricher:
    """Add rich metadata to SEC filing chunks for better retrieval."""

    def __init__(self):
        """Initialize the metadata enricher with patterns and configurations."""
        # Financial patterns
        self.monetary_pattern = re.compile(
            r'\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(billion|million|thousand|trillion|B|M|K|T)?',
            re.IGNORECASE
        )
        self.percentage_pattern = re.compile(
            r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*percent',
            re.IGNORECASE
        )
        self.ratio_pattern = re.compile(
            r'(\d+(?:\.\d+)?)\s*(?:to|:)\s*(\d+(?:\.\d+)?)',
            re.IGNORECASE
        )

        # Temporal patterns
        self.fiscal_year_pattern = re.compile(
            r'(?:fiscal\s+year|FY|year)\s*(\d{4})',
            re.IGNORECASE
        )
        self.quarter_pattern = re.compile(
            r'Q([1-4])\s*(?:fiscal\s+year|FY)?\s*(\d{4})?',
            re.IGNORECASE
        )
        self.date_pattern = re.compile(
            r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
            re.IGNORECASE
        )

        # Company/ticker patterns
        self.ticker_pattern = re.compile(
            r'\b([A-Z]{1,5})\b(?:\s+(?:Inc\.|Corporation|Corp\.|Ltd\.|Limited))?'
        )

        # Topic keywords for semantic tagging
        self.topic_keywords = {
            'revenue': ['revenue', 'sales', 'income', 'earnings'],
            'expenses': ['expenses', 'costs', 'expenditure', 'spending', 'opex', 'capex'],
            'profitability': ['margin', 'profit', 'profitability', 'ebitda', 'operating income'],
            'growth': ['growth', 'increase', 'expansion', 'grew', 'accelerate'],
            'decline': ['decline', 'decrease', 'reduction', 'fell', 'dropped'],
            'risks': ['risk', 'uncertainty', 'adverse', 'potential', 'may', 'could'],
            'competition': ['competition', 'competitive', 'competitor', 'market share'],
            'regulation': ['regulatory', 'regulation', 'compliance', 'legal', 'government'],
            'technology': ['technology', 'innovation', 'AI', 'artificial intelligence', 'machine learning'],
            'sustainability': ['sustainability', 'environmental', 'ESG', 'carbon', 'climate'],
            'manufacturing': ['manufacturing', 'production', 'facilities', 'capacity'],
            'supply_chain': ['supply chain', 'suppliers', 'inventory', 'logistics'],
            'research_development': ['research', 'development', 'R&D', 'innovation'],
            'market_conditions': ['market', 'economic', 'demand', 'conditions'],
        }

        # Financial metrics and KPIs
        self.financial_metrics = {
            'revenue_metrics': ['total revenue', 'net revenue', 'gross revenue', 'sales'],
            'cost_metrics': ['cost of goods sold', 'COGS', 'operating expenses', 'SG&A'],
            'margin_metrics': ['gross margin', 'operating margin', 'net margin', 'EBITDA margin'],
            'cash_metrics': ['cash flow', 'free cash flow', 'operating cash flow'],
            'balance_sheet': ['total assets', 'total liabilities', 'equity', 'debt'],
            'per_share': ['earnings per share', 'EPS', 'book value per share'],
        }

        # Forward-looking statement indicators
        self.forward_looking_indicators = [
            'expect', 'anticipate', 'believe', 'estimate', 'intend', 'may', 'will',
            'should', 'could', 'plan', 'project', 'forecast', 'target', 'goal'
        ]

        # Risk sentiment words
        self.risk_words = [
            'risk', 'risks', 'uncertain', 'uncertainty', 'adverse', 'adversely',
            'negative', 'negatively', 'harm', 'harmful', 'loss', 'losses', 'fail',
            'failure', 'decline', 'decrease', 'reduce', 'reduced', 'threat'
        ]

    def enrich_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enrich a chunk with comprehensive metadata.

        Args:
            chunk: Chunk dictionary from AgenticChunker

        Returns:
            Enriched chunk with additional metadata
        """
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})

        # Extract entities
        financial_entities = self.extract_financial_entities(text)
        temporal_entities = self.extract_temporal_entities(text)
        companies = self.extract_companies(text)

        # Classify chunk
        chunk_type = self.classify_chunk_type(text, metadata)

        # Generate semantic tags
        semantic_tags = self.generate_semantic_tags(text)

        # Identify financial metrics
        metrics = self.identify_financial_metrics(text)

        # Detect forward-looking statements
        is_forward_looking = self.detect_forward_looking(text)

        # Analyze risk sentiment
        risk_score = self.analyze_risk_sentiment(text)

        # Create hierarchical path
        section_path = self.create_section_path(metadata)

        # Generate search-optimized text
        search_text = self.create_search_text(chunk, financial_entities, temporal_entities)

        # Add all enriched metadata
        enrichment = {
            "enriched_metadata": {
                "financial_entities": [asdict(e) for e in financial_entities],
                "temporal_entities": [asdict(e) for e in temporal_entities],
                "companies_mentioned": companies,
                "chunk_type": chunk_type,
                "semantic_tags": semantic_tags,
                "financial_metrics": metrics,
                "is_forward_looking": is_forward_looking,
                "risk_score": risk_score,
                "section_path": section_path,
                "has_numerical_data": len(financial_entities) > 0,
                "has_temporal_data": len(temporal_entities) > 0,
                "entity_count": {
                    "monetary": sum(1 for e in financial_entities if e.entity_type == "monetary"),
                    "percentage": sum(1 for e in financial_entities if e.entity_type == "percentage"),
                    "dates": len(temporal_entities),
                },
            },
            "search_text": search_text,
        }

        # Merge with original chunk
        enriched_chunk = {**chunk, **enrichment}

        logger.debug(f"Enriched chunk with {len(financial_entities)} financial entities, "
                    f"{len(semantic_tags)} semantic tags")

        return enriched_chunk

    def extract_financial_entities(self, text: str) -> List[FinancialEntity]:
        """
        Extract financial entities (monetary values, percentages, ratios).

        Args:
            text: Text to extract from

        Returns:
            List of FinancialEntity objects
        """
        entities = []

        # Extract monetary values
        for match in self.monetary_pattern.finditer(text):
            value_str = match.group(1).replace(',', '')
            multiplier_str = match.group(2)

            # Normalize value
            value = float(value_str)
            if multiplier_str:
                multipliers = {
                    'thousand': 1_000, 'k': 1_000,
                    'million': 1_000_000, 'm': 1_000_000,
                    'billion': 1_000_000_000, 'b': 1_000_000_000,
                    'trillion': 1_000_000_000_000, 't': 1_000_000_000_000,
                }
                value *= multipliers.get(multiplier_str.lower(), 1)

            entities.append(FinancialEntity(
                value=match.group(0),
                entity_type="monetary",
                normalized_value=value,
                currency="USD",
                context=self._extract_context(text, match.start(), match.end())
            ))

        # Extract percentages
        for match in self.percentage_pattern.finditer(text):
            value_str = match.group(1) or match.group(2)
            if value_str:
                entities.append(FinancialEntity(
                    value=match.group(0),
                    entity_type="percentage",
                    normalized_value=float(value_str),
                    context=self._extract_context(text, match.start(), match.end())
                ))

        # Extract ratios
        for match in self.ratio_pattern.finditer(text):
            entities.append(FinancialEntity(
                value=match.group(0),
                entity_type="ratio",
                normalized_value=float(match.group(1)) / float(match.group(2)),
                context=self._extract_context(text, match.start(), match.end())
            ))

        return entities

    def extract_temporal_entities(self, text: str) -> List[TemporalEntity]:
        """
        Extract temporal references (dates, quarters, fiscal years).

        Args:
            text: Text to extract from

        Returns:
            List of TemporalEntity objects
        """
        entities = []

        # Extract fiscal years
        for match in self.fiscal_year_pattern.finditer(text):
            year = int(match.group(1))
            entities.append(TemporalEntity(
                text=match.group(0),
                entity_type="fiscal_year",
                year=year,
                normalized=f"FY{year}"
            ))

        # Extract quarters
        for match in self.quarter_pattern.finditer(text):
            quarter = int(match.group(1))
            year = int(match.group(2)) if match.group(2) else None
            entities.append(TemporalEntity(
                text=match.group(0),
                entity_type="quarter",
                quarter=quarter,
                year=year,
                normalized=f"Q{quarter} {year}" if year else f"Q{quarter}"
            ))

        # Extract dates
        for match in self.date_pattern.finditer(text):
            entities.append(TemporalEntity(
                text=match.group(0),
                entity_type="date",
                normalized=match.group(0)
            ))

        return entities

    def extract_companies(self, text: str) -> List[str]:
        """
        Extract company names and ticker symbols.

        Args:
            text: Text to extract from

        Returns:
            List of company identifiers
        """
        companies = set()

        # Look for ticker symbols (all caps, 1-5 characters)
        for match in self.ticker_pattern.finditer(text):
            ticker = match.group(1)
            # Filter out common words that look like tickers
            if ticker not in ['THE', 'AND', 'FOR', 'ARE', 'WAS', 'NOT', 'BUT', 'CAN']:
                companies.add(ticker)

        return sorted(list(companies))

    def classify_chunk_type(self, text: str, metadata: Dict[str, Any]) -> str:
        """
        Classify the type of chunk content.

        Args:
            text: Chunk text
            metadata: Chunk metadata

        Returns:
            Chunk type classification
        """
        text_lower = text.lower()
        section = metadata.get("section", "").lower()

        # Check section first
        if "risk" in section:
            return "risk_factor"
        elif "md&a" in section or "management" in section:
            return "management_discussion"
        elif "financial" in section:
            return "financial_statement"
        elif "business" in section:
            return "business_description"

        # Content-based classification
        has_numbers = bool(re.search(r'\d', text))
        has_monetary = bool(self.monetary_pattern.search(text))
        has_forward_looking = self.detect_forward_looking(text)

        risk_word_count = sum(1 for word in self.risk_words if word in text_lower)

        if risk_word_count > 3:
            return "risk_factor"
        elif has_forward_looking:
            return "forward_looking_statement"
        elif has_monetary and has_numbers:
            return "financial_data"
        elif has_numbers:
            return "quantitative_narrative"
        else:
            return "qualitative_narrative"

    def generate_semantic_tags(self, text: str) -> List[str]:
        """
        Generate semantic tags based on content.

        Args:
            text: Text to tag

        Returns:
            List of relevant tags
        """
        tags = set()
        text_lower = text.lower()

        # Check topic keywords
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                tags.add(topic)

        return sorted(list(tags))

    def identify_financial_metrics(self, text: str) -> List[str]:
        """
        Identify specific financial metrics mentioned.

        Args:
            text: Text to analyze

        Returns:
            List of identified metrics
        """
        metrics = []
        text_lower = text.lower()

        for category, metric_list in self.financial_metrics.items():
            for metric in metric_list:
                if metric.lower() in text_lower:
                    metrics.append(metric)

        return metrics

    def detect_forward_looking(self, text: str) -> bool:
        """
        Detect if text contains forward-looking statements.

        Args:
            text: Text to analyze

        Returns:
            True if forward-looking statements detected
        """
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in self.forward_looking_indicators)

    def analyze_risk_sentiment(self, text: str) -> float:
        """
        Analyze risk sentiment in text.

        Args:
            text: Text to analyze

        Returns:
            Risk score (0.0 to 1.0, higher = more risk-oriented)
        """
        text_lower = text.lower()
        words = text_lower.split()
        total_words = len(words)

        if total_words == 0:
            return 0.0

        risk_word_count = sum(1 for word in words if word.strip('.,;:!?') in self.risk_words)
        return min(risk_word_count / total_words * 10, 1.0)  # Normalize to 0-1

    def create_section_path(self, metadata: Dict[str, Any]) -> str:
        """
        Create hierarchical section path for the chunk.

        Args:
            metadata: Chunk metadata

        Returns:
            Section path string
        """
        filing_type = metadata.get("filing_type", "Unknown")
        section = metadata.get("section", "Unknown")

        # Format section name nicely
        section_formatted = section.replace("_", " ").title()

        return f"{filing_type} > {section_formatted}"

    def create_search_text(
        self,
        chunk: Dict[str, Any],
        financial_entities: List[FinancialEntity],
        temporal_entities: List[TemporalEntity]
    ) -> str:
        """
        Create search-optimized text combining chunk text with metadata.

        Args:
            chunk: Original chunk
            financial_entities: Extracted financial entities
            temporal_entities: Extracted temporal entities

        Returns:
            Search-optimized text
        """
        parts = []

        # Add section path
        metadata = chunk.get("metadata", {})
        section_path = self.create_section_path(metadata)
        parts.append(f"Section: {section_path}")

        # Add ticker/company
        ticker = metadata.get("ticker", "")
        if ticker:
            parts.append(f"Company: {ticker}")

        # Add temporal context
        if temporal_entities:
            periods = [e.normalized for e in temporal_entities if e.normalized]
            if periods:
                parts.append(f"Period: {', '.join(periods[:3])}")

        # Add key financial values
        if financial_entities:
            monetary = [e for e in financial_entities if e.entity_type == "monetary"]
            if monetary:
                values = [e.value for e in monetary[:3]]
                parts.append(f"Financial values: {', '.join(values)}")

        # Add main text
        parts.append(chunk.get("text", ""))

        return " | ".join(parts)

    def _extract_context(self, text: str, start: int, end: int, window: int = 30) -> str:
        """
        Extract context around a match.

        Args:
            text: Full text
            start: Match start position
            end: Match end position
            window: Number of characters before/after

        Returns:
            Context string
        """
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        context = text[context_start:context_end].strip()

        # Clean up
        context = re.sub(r'\s+', ' ', context)

        return context

    def enrich_chunks_batch(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Enrich multiple chunks in batch.

        Args:
            chunks: List of chunks to enrich
            show_progress: Whether to show progress

        Returns:
            List of enriched chunks
        """
        enriched_chunks = []

        for idx, chunk in enumerate(chunks):
            if show_progress and idx % 10 == 0:
                logger.info(f"Enriching chunk {idx + 1}/{len(chunks)}")

            enriched = self.enrich_chunk(chunk)
            enriched_chunks.append(enriched)

        logger.info(f"Enriched {len(enriched_chunks)} chunks")
        return enriched_chunks


# Example usage
if __name__ == "__main__":
    import json

    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Sample chunk
    sample_chunk = {
        "text": "Tesla, Inc. reported total revenue of $96.8 billion for fiscal year 2023, "
                "representing a 19% increase from fiscal year 2022. Automotive revenue was "
                "$82.4 billion. The company expects continued growth in 2024 driven by new "
                "product launches and expansion of manufacturing capacity. However, the company "
                "faces risks related to supply chain disruptions and increasing competition in "
                "the electric vehicle market.",
        "propositions": [
            "Tesla, Inc. reported total revenue of $96.8 billion for fiscal year 2023.",
            "Total revenue represents a 19% increase from fiscal year 2022.",
            "Automotive revenue was $82.4 billion.",
            "The company expects continued growth in 2024.",
            "Growth will be driven by new product launches and manufacturing expansion.",
            "The company faces risks related to supply chain disruptions.",
            "Competition in the electric vehicle market is increasing."
        ],
        "metadata": {
            "ticker": "TSLA",
            "filing_type": "10-K",
            "section": "management_discussion",
            "file_name": "10k-2023.html",
        },
        "token_count": 95,
        "proposition_count": 7,
    }

    # Create enricher
    enricher = ChunkMetadataEnricher()

    # Enrich chunk
    enriched = enricher.enrich_chunk(sample_chunk)

    # Display results
    print("=" * 70)
    print("CHUNK METADATA ENRICHMENT EXAMPLE")
    print("=" * 70)

    print("\n[Original Chunk]")
    print(f"Text: {sample_chunk['text'][:100]}...")
    print(f"Propositions: {len(sample_chunk['propositions'])}")

    print("\n[Enriched Metadata]")
    enriched_meta = enriched["enriched_metadata"]

    print(f"\nChunk Type: {enriched_meta['chunk_type']}")
    print(f"Section Path: {enriched_meta['section_path']}")
    print(f"Is Forward-Looking: {enriched_meta['is_forward_looking']}")
    print(f"Risk Score: {enriched_meta['risk_score']:.2f}")

    print(f"\nFinancial Entities ({len(enriched_meta['financial_entities'])}):")
    for entity in enriched_meta['financial_entities'][:5]:
        print(f"  - {entity['value']} ({entity['entity_type']})")
        if entity.get('normalized_value'):
            print(f"    Normalized: {entity['normalized_value']:,.2f}")

    print(f"\nTemporal Entities ({len(enriched_meta['temporal_entities'])}):")
    for entity in enriched_meta['temporal_entities']:
        print(f"  - {entity['text']} ({entity['entity_type']})")

    print(f"\nSemantic Tags ({len(enriched_meta['semantic_tags'])}):")
    for tag in enriched_meta['semantic_tags']:
        print(f"  - {tag}")

    print(f"\nFinancial Metrics ({len(enriched_meta['financial_metrics'])}):")
    for metric in enriched_meta['financial_metrics']:
        print(f"  - {metric}")

    print(f"\nCompanies Mentioned ({len(enriched_meta['companies_mentioned'])}):")
    for company in enriched_meta['companies_mentioned']:
        print(f"  - {company}")

    print("\n[Search-Optimized Text]")
    print(enriched["search_text"][:300] + "...")

    print("\n[Entity Counts]")
    counts = enriched_meta['entity_count']
    print(f"Monetary: {counts['monetary']}")
    print(f"Percentage: {counts['percentage']}")
    print(f"Dates: {counts['dates']}")

    # Save to JSON for inspection
    with open("enriched_chunk_sample.json", "w") as f:
        json.dump(enriched, f, indent=2)

    print("\n✓ Saved enriched chunk to enriched_chunk_sample.json")
