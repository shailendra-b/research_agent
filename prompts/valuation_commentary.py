"""
Prompt templates for valuation peer comparison commentary.
"""

VALUATION_COMMENTARY_PROMPT = """\
You are a CFA-qualified equity research analyst. Below is a peer comparison table for \
{company_name} ({ticker}) vs. its sector peers.

Company: {ticker}
Peer Comparison Table:
{table_text}

Sector Medians:
{medians_text}

Flags (metrics where {ticker} differs >20% from sector median):
{flags_text}

Write 2-3 sentences assessing whether {company_name} appears:
- OVERVALUED: Trading at a premium to peers without clear justification
- FAIRLY VALUED: Roughly in line with peer group
- UNDERVALUED: Trading at a discount that may represent opportunity

Be specific: cite the valuation metric(s) that drive your conclusion.
Reference the growth and margin profile to contextualize multiples.

Valuation Commentary:"""
