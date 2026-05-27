"""
Prompt templates for Wikipedia-based company summarization.
"""

WIKI_SUMMARY_PROMPT = """\
You are a senior equity research analyst writing an investment brief.
Below are excerpts from the Wikipedia article about {company_name}.

Write a 280-320 word summary covering:
1. **Business Model**: How does the company generate revenue? What are its main business segments?
2. **Competitive Moat**: What are the key competitive advantages (network effects, IP, brand, switching costs, scale)?
3. **Key Products/Services**: The most important products or services and their market position
4. **Historical Context**: Key milestones, pivots, or transformations that shaped the current company

Use clear, professional language appropriate for an investment brief.
Do not copy verbatim from the source — synthesize and interpret.

--- WIKIPEDIA CONTENT ---
{content}
--- END ---

Investment Brief Summary (280-320 words):"""
