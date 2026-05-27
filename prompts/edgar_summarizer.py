"""
Prompt templates for EDGAR filing summarization.
"""

BUSINESS_SUMMARY_PROMPT = """\
You are a senior equity research analyst. Below is the "Business" section (Item 1) \
from a recent SEC 10-K or 10-Q filing.

Summarize this in 200-250 words for an investment brief. Focus on:
- Core business activities and revenue sources
- Key products, services, and markets
- Geographic footprint
- Any recent strategic shifts

Be factual and concise. Do not include boilerplate legal language.

--- FILING TEXT ---
{text}
--- END ---

Summary:"""

RISK_FACTORS_PROMPT = """\
You are a senior equity research analyst. Below is the "Risk Factors" section (Item 1A) \
from a recent SEC 10-K or 10-Q filing.

Extract and list the 5-7 MOST MATERIAL risks for an investor. For each risk:
- Write 1-2 concise sentences
- Focus on specific, company-relevant risks (not boilerplate)
- Prioritize: financial risks, competitive risks, regulatory risks, execution risks

Return as a numbered list. No preamble.

--- FILING TEXT ---
{text}
--- END ---

Top Material Risk Factors:"""

MDA_SUMMARY_PROMPT = """\
You are a senior equity research analyst. Below is the "Management's Discussion & Analysis" \
(MD&A) section from a recent SEC 10-K or 10-Q filing.

Summarize this in 200-250 words for an investment brief. Focus on:
- Revenue and earnings trajectory
- Management's explanation of key performance drivers
- Forward-looking statements and guidance
- Any notable one-time items or trends

Be factual. Attribute views to management where appropriate.

--- FILING TEXT ---
{text}
--- END ---

MD&A Summary:"""

INSIDER_COMMENTARY_PROMPT = """\
You are a senior equity research analyst. Below is a summary of insider transactions \
(Form 4 filings) from the past 90 days for {company_name} ({ticker}).

Insider Transactions:
{transactions_text}

Write 2-3 sentences analyzing the insider activity signal:
- Is the net activity a buy signal, sell signal, or inconclusive?
- Are the transaction volumes significant relative to typical insider activity?
- Any notable officer activity (CEO, CFO)?

Be direct and analytical. No preamble.

Insider Activity Commentary:"""
