"""
Prompt templates for news sentiment analysis.
"""

SENTIMENT_CLASSIFICATION_PROMPT = """\
You are a financial news analyst. Below is a list of news headlines and descriptions \
about {company_name} ({ticker}) from the past 30 days.

For each headline, classify it as:
- POSITIVE: Good news for investors (earnings beat, new products, partnerships, market share gains)
- NEGATIVE: Bad news for investors (earnings miss, lawsuits, leadership issues, competitive threats, macro headwinds)
- NEUTRAL: No clear investor impact (routine announcements, factual updates)

Then write a 3-4 sentence summary of the overall news narrative from an investor perspective.

Headlines:
{headlines_text}

Respond in this exact JSON format:
{{
  "classifications": [
    {{"index": 0, "sentiment": "POSITIVE|NEGATIVE|NEUTRAL", "reason": "brief reason"}},
    ...
  ],
  "narrative": "3-4 sentence summary of the overall news narrative",
  "overall_sentiment": "Bullish|Neutral|Bearish"
}}

JSON Response:"""
