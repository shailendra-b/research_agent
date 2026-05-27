# 🔍 Company Deep-Dive Agent

> **Automated multi-source investment research briefs for any stock ticker.**
> Powered by LangGraph parallel agents + LLM synthesis (OpenAI / Anthropic / Ollama).

---

## What It Does

Input a ticker symbol → get a comprehensive investment research brief in ~60–90 seconds, saved as both **Markdown** and a **styled HTML webpage**.

The agent orchestrates **5 specialized sub-agents in parallel**:

| Agent | Data Source | What It Fetches |
|-------|------------|-----------------|
| 📋 **EDGAR** | SEC EDGAR REST API | 10-K/10-Q filings, risk factors, MD&A, insider Form 4 transactions |
| 📈 **yFinance** | Yahoo Finance | Price, P/E, EV/EBITDA, revenue, margins, cash flow, balance sheet |
| 📰 **News/GDELT** | NewsAPI + GDELT | Headlines (30 days), LLM sentiment classification |
| 🌐 **Wikipedia** | MediaWiki API | Business model, history, competitive moat |
| ⚖️ **Valuation** | Yahoo Finance | Peer comparison table, relative valuation commentary |

The outputs are merged and passed to an **LLM synthesis node** that writes a structured 8-section research brief.

---

## Output Example

```
# Microsoft Corporation (MSFT) — Investment Research Brief
> Generated: 2026-05-27 | Sector: Technology | Industry: Software—Infrastructure

## 1. Executive Summary
## 2. Business Model & Competitive Moat
## 3. Financial Summary (tables)
## 4. Valuation & Peer Comparables (comparison table)
## 5. Recent News & Sentiment [BULLISH]
## 6. Risk Factors (bullet list)
## 7. Management & Insider Activity (transaction table)
## 8. Data Sources & Disclaimers
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/company-deep-dive-agent.git
cd company-deep-dive-agent
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your keys
```

Required keys:
- `OPENAI_API_KEY` — if using OpenAI (default)
- `ANTHROPIC_API_KEY` — if using Anthropic Claude
- `NEWSAPI_KEY` — optional (falls back to GDELT if not set)

### 3. Run

```bash
python main.py --ticker MSFT
```

---

## CLI Usage

```bash
# Basic run
python main.py --ticker MSFT

# Use Anthropic Claude instead of OpenAI
python main.py --ticker AAPL --llm anthropic --model claude-sonnet-4-6

# Force re-fetch (skip cache)
python main.py --ticker TSLA --no-cache

# Custom output directory
python main.py --ticker NVDA --output-dir ~/research/reports

# Verbose logging
python main.py --ticker GOOGL --verbose
```

---

## Configuration

Edit `config.yaml` to change default LLM provider, cache TTL, and output settings:

```yaml
llm:
  provider: "openai"    # openai | anthropic | ollama
  model: "gpt-4o"
  temperature: 0.3
  max_tokens: 4096

data:
  cache_enabled: true
  cache_ttl_hours: 24

output:
  directory: "./output"
  formats: [markdown, html]
```

---

## Architecture

```
User Input: Ticker Symbol
       │
       ▼
 Orchestrator Node  ← resolves ticker, CIK, creates cache dir
       │  fans out in PARALLEL
  ┌────┴─────────────────────────────────────────┐
  ▼          ▼          ▼          ▼             ▼
EDGAR    yFinance    News/GDELT  Wikipedia   Valuation
Agent     Agent       Agent      Agent        Agent
  └────────────────────┬────────────────────────┘
                       ▼
                  Merge Node  ← validates, handles failures
                       │
                       ▼
                Synthesis Node  ← LLM writes the brief
                       │
                       ▼
                Renderer Node  ← saves .md and .html
```

### LangGraph Fan-out / Fan-in

The five sub-agents run **concurrently** (LangGraph parallel branch execution). The merge node acts as a **barrier** — it only runs after all five branches complete.

Each sub-agent writes to its own isolated `GraphState` field, so there are no write conflicts. Partial failures are caught and logged to `state.errors` without aborting the run.

---

## Project Structure

```
company-deep-dive-agent/
├── main.py                      # CLI entry point
├── config.yaml                  # LLM & output configuration
├── requirements.txt
├── .env.example
├── CLAUDE.md                    # Claude Code developer guide
│
├── graph/
│   ├── state.py                 # GraphState TypedDict
│   ├── graph_builder.py         # LangGraph wiring
│   └── nodes/
│       ├── orchestrator.py
│       ├── edgar_agent.py
│       ├── yfinance_agent.py
│       ├── news_agent.py
│       ├── wiki_agent.py
│       ├── valuation_agent.py
│       ├── merge_node.py
│       ├── synthesis_node.py
│       └── renderer_node.py
│
├── tools/
│   ├── edgar_tools.py
│   ├── yfinance_tools.py
│   ├── news_tools.py
│   ├── wiki_tools.py
│   └── llm_loader.py
│
├── prompts/
│   ├── edgar_summarizer.py
│   ├── news_sentiment.py
│   ├── wiki_summarizer.py
│   ├── valuation_commentary.py
│   └── synthesis_brief.py
│
├── templates/
│   └── report_template.html     # Self-contained HTML (no CDN)
│
├── output/                      # Generated reports
└── cache/                       # Raw data cache
```

---

## Dependencies

Core: `langchain`, `langgraph`, `langchain-openai`, `langchain-anthropic`, `langchain-ollama`

Data: `yfinance`, `wikipedia`, `requests`, `beautifulsoup4`

Output: `markdown`, `jinja2`, `rich`

See `requirements.txt` for pinned versions.

---

## Extending the Agent

### Add a new data source

1. Create `graph/nodes/my_agent.py` with `my_agent_node(state: GraphState) -> dict`
2. Add field to `graph/state.py`
3. Wire into `graph/graph_builder.py` (fan-out + fan-in edges)
4. Handle in `merge_node.py` and `synthesis_node.py`

### Switch LLM provider

```bash
python main.py --ticker AAPL --llm anthropic --model claude-opus-4-7
```

### Use a local Ollama model

```bash
# Start Ollama with llama3
ollama run llama3

# Run the agent
python main.py --ticker MSFT --llm ollama --model llama3
```

---

## Roadmap (v2)

- [ ] Earnings call transcript agent (Motley Fool / SeekingAlpha scraper)
- [ ] Options flow agent (Quiver Quant API)
- [ ] Human-in-the-loop review node (LangGraph interrupt)
- [ ] Vector store RAG for cross-company queries (ChromaDB)
- [ ] Watchlist nightly mode (run for multiple tickers)
- [ ] Streamlit UI wrapper

---

## Disclaimer

> This tool is for **informational and educational purposes only**. Nothing generated by this agent constitutes financial advice, investment recommendations, or an offer to buy or sell any security. Always conduct your own due diligence and consult a qualified financial advisor before making investment decisions.

---

## License

MIT
