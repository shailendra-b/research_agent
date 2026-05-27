"""
Wikipedia helper — fetch company background using the wikipedia library.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

SECTIONS_OF_INTEREST = [
    "history",
    "business",
    "products",
    "services",
    "subsidiaries",
    "operations",
    "overview",
    "background",
]


def search_wikipedia(query: str) -> Optional[str]:
    """
    Search Wikipedia and return the best matching page title.
    Returns None if no results found.
    """
    try:
        import wikipedia  # noqa: PLC0415

        results = wikipedia.search(query, results=5)
        if not results:
            return None
        # Prefer exact or near-exact matches
        query_lower = query.lower()
        for title in results:
            if query_lower in title.lower() or title.lower() in query_lower:
                return title
        return results[0]
    except Exception as exc:
        logger.error("Wikipedia search failed for '%s': %s", query, exc)
        return None


def fetch_wikipedia_page(title: str) -> Optional[object]:
    """
    Fetch a Wikipedia page object by title.
    Handles disambiguation and missing pages gracefully.
    Returns None on failure.
    """
    try:
        import wikipedia  # noqa: PLC0415

        return wikipedia.page(title, auto_suggest=False)
    except Exception as e:
        error_name = type(e).__name__
        if "DisambiguationError" in error_name:
            try:
                # Try first option from disambiguation
                options = e.options  # type: ignore[attr-defined]
                if options:
                    return wikipedia.page(options[0], auto_suggest=False)
            except Exception:
                pass
        elif "PageError" in error_name:
            # Try with auto_suggest
            try:
                import wikipedia  # noqa: PLC0415
                return wikipedia.page(title, auto_suggest=True)
            except Exception:
                pass
        logger.error("Wikipedia page fetch failed for '%s': %s", title, e)
        return None


def extract_relevant_sections(page_content: str, max_chars: int = 8000) -> str:
    """
    Extract introduction and relevant sections from Wikipedia page content.
    Returns a string of extracted text, truncated to max_chars.
    """
    lines = page_content.split("\n")
    extracted: list[str] = []
    in_relevant_section = True  # Start with intro (before first ==)
    current_section_lines: list[str] = []
    current_section_relevant = True

    for line in lines:
        # Detect section headings (== Heading ==)
        heading_match = re.match(r"^(==+)\s*(.+?)\s*\1$", line)
        if heading_match:
            if current_section_relevant and current_section_lines:
                extracted.extend(current_section_lines)
            current_section_lines = [line]
            section_title = heading_match.group(2).lower()
            current_section_relevant = any(
                keyword in section_title for keyword in SECTIONS_OF_INTEREST
            )
        else:
            current_section_lines.append(line)

    # Don't forget the last section
    if current_section_relevant and current_section_lines:
        extracted.extend(current_section_lines)

    result = "\n".join(extracted)
    return result[:max_chars]


def parse_founded_year(content: str) -> Optional[str]:
    """Extract founding year from Wikipedia content using regex heuristics."""
    patterns = [
        r"founded\s+(?:in\s+)?(\d{4})",
        r"incorporated\s+(?:in\s+)?(\d{4})",
        r"established\s+(?:in\s+)?(\d{4})",
        r"\((\d{4})[–-]present\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            year = match.group(1)
            if 1800 <= int(year) <= 2025:
                return year
    return None


def parse_headquarters(content: str) -> Optional[str]:
    """Extract headquarters location from Wikipedia content."""
    patterns = [
        r"headquartered?\s+in\s+([A-Z][^,.]+(?:,\s*[A-Z][^,.]+)?)",
        r"headquarters[:\s]+([A-Z][^,\n]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            hq = match.group(1).strip()
            if len(hq) < 60:
                return hq
    return None


def extract_key_items(content: str, item_type: str, max_items: int = 8) -> list[str]:
    """
    Extract a list of key products or subsidiaries from Wikipedia content.
    Uses simple heuristics: lines in bulleted/listed sections.
    """
    items: list[str] = []
    in_section = False

    for line in content.split("\n"):
        heading_match = re.match(r"^(==+)\s*(.+?)\s*\1$", line)
        if heading_match:
            section_title = heading_match.group(2).lower()
            in_section = item_type.lower() in section_title
            continue

        if in_section and line.strip():
            # Clean up wiki markup
            clean = re.sub(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", r"\1", line)
            clean = re.sub(r"\{\{[^}]+\}\}", "", clean)
            clean = clean.strip(" *:#\t")
            if clean and len(clean) > 3 and len(clean) < 100:
                items.append(clean)
                if len(items) >= max_items:
                    break

    return items
