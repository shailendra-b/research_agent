# Company Deep-Dive Agent — Claude Code Guide

## Project Overview

A **LangGraph-based multi-agent system** that generates comprehensive investment research briefs for any stock ticker. Five specialized sub-agents run in parallel (EDGAR, yFinance, News/GDELT, Wikipedia, Valuation) and their outputs are merged, synthesized by an LLM, and rendered as Markdown + styled HTML.

## Architecture

```
CLI (main.py)
  └── LangGraph StateGraph (graph/graph_builder.py)
        ├── orchestrator      → resolves ticker, creates cache dir
        ├── [PARALLEL BRANCH]
        │   ├── edgar_agent   → SEC 10-K/10-Q + Form 4
        │   ├── yfinance_agent→ price, ratios, financials
        │   ├── news_agent    → NewsAPI + GDELT + sentiment
        │   ├── wiki_agent    → Wikipedia summary
        │   └── valuation_agent→ peer comps + commentary
        ├── merge             → collect + validate
        ├── synthesis         → LLM writes full brief
        └── renderer          → saves .md and .html
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and fill in your API keys
cp .env.example .env

# 3. Run the agent
python main.py --ticker MSFT
```

## Key Files

| File | Purpose |
|------|---------|
| `main.py` | CLI entry point — argument parsing, graph invocation |
| `config.yaml` | LLM provider, model, cache, output config |
| `graph/state.py` | `GraphState` TypedDict — shared state schema |
| `graph/graph_builder.py` | LangGraph wiring (fan-out / fan-in) |
| `graph/nodes/orchestrator.py` | Ticker resolution + CIK lookup |
| `graph/nodes/edgar_agent.py` | SEC EDGAR filings parser |
| `graph/nodes/yfinance_agent.py` | Yahoo Finance data fetcher |
| `graph/nodes/news_agent.py` | NewsAPI + GDELT sentiment agent |
| `graph/nodes/wiki_agent.py` | Wikipedia summarizer |
| `graph/nodes/valuation_agent.py` | Peer comparison builder |
| `graph/nodes/merge_node.py` | Fan-in merge + validation |
| `graph/nodes/synthesis_node.py` | Master LLM synthesis |
| `graph/nodes/renderer_node.py` | Markdown + HTML output |
| `tools/llm_loader.py` | LLM abstraction (OpenAI/Anthropic/Ollama) |
| `prompts/synthesis_brief.py` | Master synthesis prompt |
| `templates/report_template.html` | Self-contained HTML template |

## Environment Variables

Required in `.env` (see `.env.example`):

```
OPENAI_API_KEY=sk-...         # if using OpenAI
ANTHROPIC_API_KEY=sk-ant-...  # if using Anthropic
NEWSAPI_KEY=                  # optional; GDELT fallback if not set
OLLAMA_BASE_URL=              # if using local Ollama
```

## CLI Reference

```bash
python main.py --ticker MSFT                            # Basic run
python main.py --ticker AAPL --llm anthropic            # Use Claude
python main.py --ticker TSLA --no-cache                 # Force re-fetch
python main.py --ticker NVDA --output-dir ./reports -v  # Verbose
```

## Adding a New Sub-Agent

1. Create `graph/nodes/my_agent.py` with a `my_agent_node(state: GraphState) -> dict` function
2. Add the output field to `graph/state.py` (`GraphState`)
3. Register in `graph/graph_builder.py`:
   - `workflow.add_node("my_agent", my_agent_node)`
   - `workflow.add_edge("orchestrator", "my_agent")`
   - `workflow.add_edge("my_agent", "merge")`
4. Handle the new field in `merge_node.py` and `synthesis_node.py`

## Switching LLM Provider

Edit `config.yaml`:
```yaml
llm:
  provider: "anthropic"
  model: "claude-sonnet-4-6"
```

Or override at runtime: `python main.py --ticker AAPL --llm anthropic --model claude-opus-4-7`

## Cache Behaviour

Raw fetched data is cached in `cache/{TICKER}_{DATE}/`. Cache TTL is controlled by `config.yaml → data.cache_ttl_hours` (default: 24h). Use `--no-cache` to force re-fetch.

## Output

Reports are saved to `./output/` as:
- `{TICKER}_research_brief_{YYYYMMDD}.md`
- `{TICKER}_research_brief_{YYYYMMDD}.html`

The HTML file is fully self-contained (no CDN dependencies).

## Development Notes

- All nodes return partial `GraphState` dicts — only include fields being updated
- The `errors` field uses `operator.add` reducer (list append across parallel branches)
- Sub-agents are isolated — failures are logged to `state.errors`, not raised
- Hard failure: if BOTH `edgar_data` AND `yfinance_data` are None, the merge node raises
- LLM calls are abstracted through `tools/llm_loader.py` — swap provider without touching agents
- Token budgets: each LLM call is capped (typically 15,000 chars input) to control costs
