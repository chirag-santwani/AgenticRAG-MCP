"""
Optimized prompts for SEC filing analysis using GPT-4o-mini.

This module contains prompt templates for:
- Proposition extraction from SEC filings
- Chunk boundary determination
- Chunk summarization and metadata generation
"""

from typing import Dict, Any


# ============================================================================
# PROPOSITION EXTRACTION PROMPTS
# ============================================================================

PROPOSITION_EXTRACTION_SYSTEM_PROMPT = """You are an expert financial analyst specializing in SEC filings analysis (10-K, 10-Q, 8-K reports).

Your task is to extract atomic propositions - clear, factual statements that can stand alone. You must preserve all numerical data, dates, percentages, and financial terminology with absolute precision.

Always return valid JSON in the exact format requested."""


PROPOSITION_EXTRACTION_PROMPT = """Break down the following SEC filing section into clear, factual propositions.

{context}

RULES FOR PROPOSITION EXTRACTION:

1. **Completeness**: Each proposition must be a complete, standalone statement that makes sense without additional context

2. **Atomicity**: Each proposition should convey ONE fact or ONE closely related set of facts
   - ✓ Good: "Total revenue for fiscal year 2023 was $96.8 billion"
   - ✗ Bad: "Revenue increased and costs decreased while margins improved"
   - Instead split into: ["Revenue for FY2023 was $X", "Revenue increased by Y%", "Costs decreased by Z%", "Margins improved to W%"]

3. **Numerical Precision**: Preserve ALL numerical data exactly as stated
   - Include: dollar amounts, percentages, dates, quantities, ratios
   - Maintain: currency symbols, units of measurement, time periods
   - Example: "$82.4 billion" not "approximately 82 billion dollars"

4. **Context Preservation**: Include sufficient context for understanding
   - ✓ Good: "Automotive segment gross margin was 18.2% in Q4 2023"
   - ✗ Bad: "Gross margin was 18.2%"

5. **Temporal Information**: Always include time periods when present
   - Fiscal years, quarters, specific dates
   - Comparative periods (YoY, QoQ)
   - Example: "Revenue increased 19% compared to fiscal year 2022"

6. **Financial Tables**: For tabular data
   - Extract each row as a separate proposition
   - Include row headers and column context
   - Maintain the relationship between metrics
   - Example: "Cash and cash equivalents as of December 31, 2023 totaled $29.1 billion"

7. **Risk Factors**: For risk disclosures
   - Each distinct risk should be a separate proposition
   - Include the nature of the risk and potential impact when stated
   - Preserve qualitative language ("material", "significant", "substantial")

8. **Forward-Looking Statements**: Preserve carefully
   - Maintain conditional language ("expects to", "anticipates", "may")
   - Include time horizons and assumptions when stated

9. **Proper Nouns**: Keep exact
   - Company names, product names, geographic locations
   - Legal entities, subsidiary names
   - Executive names and titles

10. **Comparative Statements**: Separate into individual propositions
    - Split "Revenue was $X in 2023 compared to $Y in 2022" into:
      ["Revenue in fiscal year 2023 was $X", "Revenue in fiscal year 2022 was $Y"]

11. **Avoid**:
    - Adding interpretation or analysis
    - Combining unrelated facts
    - Omitting important qualifiers or context
    - Changing terminology or wording

TEXT TO ANALYZE:
{text}

OUTPUT FORMAT:
Return ONLY a JSON object with this structure:
{{
  "propositions": [
    "proposition 1 - complete factual statement",
    "proposition 2 - complete factual statement",
    ...
  ]
}}

Extract all propositions now:"""


PROPOSITION_EXTRACTION_PROMPT_SHORT = """Extract atomic propositions from this SEC filing text. Each proposition must be:
1. A complete, standalone factual statement
2. Preserving exact numbers, dates, and percentages
3. Including company names and proper nouns
4. Focused on ONE fact or closely related facts
5. Maintaining business/financial terminology precisely

{context}

TEXT:
{text}

Return JSON: {{"propositions": ["prop1", "prop2", ...]}}"""


# ============================================================================
# CHUNK DETERMINATION PROMPTS
# ============================================================================

CHUNK_DETERMINATION_SYSTEM_PROMPT = """You are an expert at organizing SEC filing content into coherent, semantically meaningful chunks.

Your goal is to determine whether propositions belong together based on:
- Semantic similarity and topic coherence
- Financial reporting structure and conventions
- Information that would be useful to retrieve together

Always return valid JSON with your decision and reasoning."""


CHUNK_DETERMINATION_PROMPT = """Analyze whether a new proposition should be added to the current chunk or start a new chunk.

CURRENT CHUNK CONTENT:
{current_chunk}

NEW PROPOSITION:
{new_proposition}

DECISION CRITERIA:

**KEEP TOGETHER (belongs_to_current_chunk: true) if:**

1. **Same Financial Metric Family**
   - Related revenue metrics (total, segment, geographic)
   - Related cost metrics (COGS, operating expenses)
   - Related profitability metrics (gross margin, operating margin, net income)
   - Related cash flow metrics

2. **Same Time Period**
   - Same fiscal year or quarter
   - Same comparative analysis (e.g., all YoY comparisons)

3. **Same Business Segment/Product Line**
   - Automotive segment metrics together
   - Energy segment metrics together
   - Geographic region metrics together

4. **Same Risk Category**
   - Operational risks together
   - Market risks together
   - Regulatory risks together
   - Financial risks together

5. **Same Topic/Theme**
   - All related to manufacturing capacity
   - All related to R&D initiatives
   - All related to market competition
   - All related to regulatory compliance

6. **Sequential/Dependent Information**
   - Calculations that build on each other
   - Explanations that reference previous statements
   - Lists or enumerations of related items

**SEPARATE (belongs_to_current_chunk: false) if:**

1. **Different Major Topic**
   - Switching from revenue to risks
   - Switching from operations to legal proceedings
   - Switching from financial metrics to corporate governance

2. **Different Time Period** (when period is the focus)
   - Moving from 2023 metrics to 2024 projections
   - Moving from Q1 to Q2 (unless doing comparison)

3. **Different Business Segment** (when segment is the focus)
   - Moving from automotive to energy business

4. **Different Section of Filing**
   - Moving from MD&A to Risk Factors
   - Moving from Business Description to Financial Statements

5. **Unrelated Financial Metrics**
   - Mixing balance sheet items with income statement items inappropriately
   - Jumping between unrelated KPIs

6. **Logical Grouping Boundary**
   - Current chunk forms a complete, coherent narrative
   - Adding new proposition would make chunk too diverse

CONTEXT CONSIDERATIONS:
- Chunk token count: {token_count} tokens
- Maximum comfortable chunk size: ~800 tokens
- Current chunk has {proposition_count} propositions

RESPONSE FORMAT:
{{
  "belongs_to_current_chunk": true/false,
  "reason": "Brief explanation of your decision (1-2 sentences)",
  "topic_of_current_chunk": "Brief description of current chunk's main topic",
  "topic_of_new_proposition": "Brief description of new proposition's topic"
}}

Analyze and decide:"""


CHUNK_DETERMINATION_PROMPT_SHORT = """Does this new proposition belong with the current chunk?

CURRENT CHUNK: {current_chunk}
NEW PROPOSITION: {new_proposition}

Keep together if:
- Same financial metric family
- Same time period or business segment
- Same risk category or topic
- Related/sequential information

Separate if:
- Different major topic
- Different filing section
- Unrelated metrics
- Current chunk is complete and coherent

JSON response: {{"belongs_to_current_chunk": true/false, "reason": "explanation"}}"""


# ============================================================================
# CHUNK SUMMARY PROMPTS
# ============================================================================

CHUNK_SUMMARY_SYSTEM_PROMPT = """You are an expert at analyzing and summarizing SEC filing content.

Your summaries should be:
- Concise but informative
- Highlighting key financial metrics and facts
- Useful for semantic search and retrieval
- Preserving important numerical data in the summary

Always return valid JSON with the requested summary information."""


CHUNK_SUMMARY_PROMPT = """Generate a comprehensive summary and metadata for this chunk of SEC filing content.

CHUNK TEXT:
{chunk_text}

CONTEXT:
- Filing Type: {filing_type}
- Company: {company}
- Section: {section}
- Number of propositions: {proposition_count}

GENERATE:

1. **Main Topic/Theme**:
   - What is this chunk primarily about?
   - 1-2 sentences maximum
   - Be specific (not just "financial metrics" but "automotive revenue and gross margin metrics for FY2023")

2. **Key Metrics**:
   - List the most important numerical metrics mentioned
   - Format: ["metric name: value", ...]
   - Include: revenue figures, percentages, quantities, dates
   - Maximum 5-7 key metrics

3. **Filing Section**:
   - Which section of the filing does this belong to?
   - Examples: MD&A, Risk Factors, Business Description, Financial Statements

4. **Relevance Tags**:
   - What questions or topics would this chunk help answer?
   - Format: ["tag1", "tag2", ...]
   - Examples: "revenue growth", "operating expenses", "market risks", "manufacturing capacity"
   - Maximum 5 tags

5. **Time Period**:
   - What time period is the primary focus?
   - Format: "FY2023", "Q4 2023", "Multiple periods", "Not time-specific"

6. **Business Segments** (if applicable):
   - Which business segments are discussed?
   - Format: ["Automotive", "Energy", "Services"] or ["Not segment-specific"]

7. **Summary for Search**:
   - A 2-3 sentence summary optimized for semantic search
   - Include key metrics with values
   - Use natural language that someone would use when searching
   - Example: "This content covers Tesla's automotive revenue for fiscal year 2023,
     which totaled $82.4 billion with gross margins of 18.2%. It includes year-over-year
     comparisons showing 19% revenue growth compared to FY2022."

RESPONSE FORMAT:
{{
  "main_topic": "specific description of chunk topic",
  "key_metrics": ["metric: value", "metric: value", ...],
  "filing_section": "section name",
  "relevance_tags": ["tag1", "tag2", ...],
  "time_period": "period description",
  "business_segments": ["segment1", "segment2", ...],
  "search_summary": "2-3 sentence summary with key facts and metrics"
}}

Generate summary:"""


CHUNK_SUMMARY_PROMPT_SHORT = """Summarize this SEC filing chunk.

CHUNK: {chunk_text}
CONTEXT: {filing_type}, {company}, {section}

Generate JSON:
{{
  "main_topic": "what is this about?",
  "key_metrics": ["metric: value", ...],
  "filing_section": "section name",
  "relevance_tags": ["searchable tags"],
  "time_period": "period covered",
  "search_summary": "2-3 sentence summary with key facts"
}}"""


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_proposition_extraction_prompt(
    text: str,
    context: str = "",
    use_short: bool = False
) -> Dict[str, str]:
    """
    Format the proposition extraction prompt with given text and context.

    Args:
        text: Text to extract propositions from
        context: Optional context (filing type, section, etc.)
        use_short: Whether to use short version of prompt

    Returns:
        Dict with 'system' and 'user' prompts
    """
    context_str = f"CONTEXT: {context}\n" if context else ""

    template = PROPOSITION_EXTRACTION_PROMPT_SHORT if use_short else PROPOSITION_EXTRACTION_PROMPT

    return {
        "system": PROPOSITION_EXTRACTION_SYSTEM_PROMPT,
        "user": template.format(text=text, context=context_str)
    }


def format_chunk_determination_prompt(
    current_chunk: str,
    new_proposition: str,
    token_count: int = 0,
    proposition_count: int = 0,
    use_short: bool = False
) -> Dict[str, str]:
    """
    Format the chunk determination prompt.

    Args:
        current_chunk: Current chunk text
        new_proposition: Proposition to evaluate
        token_count: Current token count
        proposition_count: Number of propositions in current chunk
        use_short: Whether to use short version

    Returns:
        Dict with 'system' and 'user' prompts
    """
    template = CHUNK_DETERMINATION_PROMPT_SHORT if use_short else CHUNK_DETERMINATION_PROMPT

    return {
        "system": CHUNK_DETERMINATION_SYSTEM_PROMPT,
        "user": template.format(
            current_chunk=current_chunk,
            new_proposition=new_proposition,
            token_count=token_count,
            proposition_count=proposition_count
        )
    }


def format_chunk_summary_prompt(
    chunk_text: str,
    filing_type: str = "Unknown",
    company: str = "Unknown",
    section: str = "Unknown",
    proposition_count: int = 0,
    use_short: bool = False
) -> Dict[str, str]:
    """
    Format the chunk summary prompt.

    Args:
        chunk_text: Text of the chunk to summarize
        filing_type: Type of filing (10-K, 10-Q, 8-K)
        company: Company ticker or name
        section: Section of filing
        proposition_count: Number of propositions in chunk
        use_short: Whether to use short version

    Returns:
        Dict with 'system' and 'user' prompts
    """
    template = CHUNK_SUMMARY_PROMPT_SHORT if use_short else CHUNK_SUMMARY_PROMPT

    return {
        "system": CHUNK_SUMMARY_SYSTEM_PROMPT,
        "user": template.format(
            chunk_text=chunk_text,
            filing_type=filing_type,
            company=company,
            section=section,
            proposition_count=proposition_count
        )
    }


# ============================================================================
# PROMPT CONFIGURATION
# ============================================================================

# Default settings for prompt usage
PROMPT_CONFIG = {
    "proposition_extraction": {
        "temperature": 0.1,
        "max_tokens": 4000,
        "model": "gpt-4o-mini",
    },
    "chunk_determination": {
        "temperature": 0.2,
        "max_tokens": 500,
        "model": "gpt-4o-mini",
    },
    "chunk_summary": {
        "temperature": 0.3,
        "max_tokens": 1000,
        "model": "gpt-4o-mini",
    }
}


# Example usage
if __name__ == "__main__":
    # Example 1: Proposition Extraction
    print("=" * 70)
    print("PROPOSITION EXTRACTION PROMPT")
    print("=" * 70)

    sample_text = """
    Tesla, Inc. reported total revenue of $96.8 billion for fiscal year 2023,
    representing a 19% increase from fiscal year 2022. Automotive revenue was
    $82.4 billion. Energy generation and storage revenue was $6.0 billion.
    """

    prompts = format_proposition_extraction_prompt(
        sample_text,
        context="10-K Filing: Management Discussion & Analysis"
    )
    print("\nSYSTEM PROMPT:")
    print(prompts["system"])
    print("\nUSER PROMPT:")
    print(prompts["user"][:500] + "...")

    # Example 2: Chunk Determination
    print("\n" + "=" * 70)
    print("CHUNK DETERMINATION PROMPT")
    print("=" * 70)

    current = "Tesla reported automotive revenue of $82.4B in FY2023."
    new_prop = "Energy revenue was $6.0B in FY2023."

    prompts = format_chunk_determination_prompt(current, new_prop, 50, 3)
    print("\nUSER PROMPT:")
    print(prompts["user"][:500] + "...")

    # Example 3: Chunk Summary
    print("\n" + "=" * 70)
    print("CHUNK SUMMARY PROMPT")
    print("=" * 70)

    chunk = """
    Tesla reported total revenue of $96.8 billion for fiscal year 2023,
    representing a 19% increase from fiscal year 2022. Automotive revenue
    was $82.4 billion with gross margins of 18.2%.
    """

    prompts = format_chunk_summary_prompt(
        chunk,
        filing_type="10-K",
        company="TSLA",
        section="MD&A",
        proposition_count=5
    )
    print("\nUSER PROMPT:")
    print(prompts["user"][:500] + "...")
