"""
Renderer Node — save Markdown brief and render styled HTML output.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from graph.state import GraphState

logger = logging.getLogger(__name__)


def renderer_node(state: GraphState) -> dict:
    """
    LangGraph node: write Markdown and render HTML research brief.

    Reads:  research_brief, ticker, company_name, sector, run_timestamp,
            news_data (for sentiment badge), valuation_data (for peer table),
            wiki_data (for metadata)
    Writes: output files, prints CLI confirmation
    Side effects: Creates files in output directory
    """
    import yaml  # noqa: PLC0415

    try:
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f)
    except Exception:
        cfg = {}

    output_dir = Path(cfg.get("output", {}).get("directory", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    ticker = state["ticker"]
    company_name = state["company_name"]
    sector = state.get("sector", "Unknown")
    industry = state.get("industry", "Unknown")
    run_timestamp = state["run_timestamp"]
    run_date = run_timestamp[:10]
    research_brief = state.get("research_brief", "")

    if not research_brief:
        logger.error("No research brief to render — research_brief is empty.")
        return {}

    # ── Derive file names ─────────────────────────────────────────────────────
    date_slug = run_date.replace("-", "")
    md_filename = f"{ticker}_research_brief_{date_slug}.md"
    html_filename = f"{ticker}_research_brief_{date_slug}.html"

    md_path = output_dir / md_filename
    html_path = output_dir / html_filename

    # ── Write Markdown ────────────────────────────────────────────────────────
    md_path.write_text(research_brief, encoding="utf-8")
    logger.info("Markdown saved: %s", md_path.resolve())

    # ── Convert to HTML ───────────────────────────────────────────────────────
    try:
        import markdown as md_lib  # noqa: PLC0415

        html_body = md_lib.markdown(
            research_brief,
            extensions=["tables", "fenced_code", "toc", "nl2br"],
        )
    except ImportError:
        logger.warning("markdown library not available — falling back to basic HTML")
        html_body = f"<pre>{research_brief}</pre>"
    except Exception as exc:
        logger.error("Markdown conversion failed: %s", exc)
        html_body = f"<pre>{research_brief}</pre>"

    # ── Sentiment badge color ─────────────────────────────────────────────────
    news_data = state.get("news_data") or {}
    sentiment = (news_data.get("sentiment_score") or "Neutral").lower()
    sentiment_color = {"bullish": "#28a745", "bearish": "#dc3545"}.get(sentiment, "#ffc107")
    sentiment_label = sentiment.capitalize()

    # ── Render full HTML ──────────────────────────────────────────────────────
    html_content = _render_html(
        html_body=html_body,
        company_name=company_name,
        ticker=ticker,
        sector=sector,
        industry=industry,
        run_date=run_date,
        sentiment_label=sentiment_label,
        sentiment_color=sentiment_color,
    )

    html_path.write_text(html_content, encoding="utf-8")
    logger.info("HTML saved: %s", html_path.resolve())

    # ── CLI confirmation ──────────────────────────────────────────────────────
    try:
        from rich.console import Console  # noqa: PLC0415
        from rich.panel import Panel  # noqa: PLC0415

        console = Console()
        console.print(
            Panel(
                f"[bold green]✅ Research brief generated successfully![/bold green]\n\n"
                f"  📄 Markdown : [cyan]{md_path.resolve()}[/cyan]\n"
                f"  🌐 HTML     : [cyan]{html_path.resolve()}[/cyan]\n\n"
                f"  Company    : {company_name} ({ticker})\n"
                f"  Sector     : {sector} | {industry}\n"
                f"  Sentiment  : {sentiment_label}\n"
                f"  Generated  : {run_date}",
                title="Company Deep-Dive Agent",
                border_style="green",
            )
        )
    except Exception:
        print(f"\n✅ Report saved:\n  {md_path}\n  {html_path}\n")

    return {}


def _render_html(
    html_body: str,
    company_name: str,
    ticker: str,
    sector: str,
    industry: str,
    run_date: str,
    sentiment_label: str,
    sentiment_color: str,
) -> str:
    """Inject HTML body into the self-contained template."""
    try:
        from jinja2 import Environment, FileSystemLoader  # noqa: PLC0415

        env = Environment(loader=FileSystemLoader("templates"), autoescape=False)
        template = env.get_template("report_template.html")
        return template.render(
            html_body=html_body,
            company_name=company_name,
            ticker=ticker,
            sector=sector,
            industry=industry,
            run_date=run_date,
            sentiment_label=sentiment_label,
            sentiment_color=sentiment_color,
        )
    except Exception as exc:
        logger.warning("Jinja2 rendering failed (%s) — using inline template", exc)
        return _inline_html_template(
            html_body, company_name, ticker, sector, industry,
            run_date, sentiment_label, sentiment_color
        )


def _inline_html_template(
    html_body, company_name, ticker, sector, industry,
    run_date, sentiment_label, sentiment_color
) -> str:
    """Minimal inline fallback template (no Jinja2 dependency)."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{company_name} ({ticker}) — Research Brief</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f8f9fa; color: #212529; }}
  .header {{ background: #1a1a2e; color: white; padding: 24px 40px; }}
  .header h1 {{ margin: 0 0 8px; font-size: 1.8rem; }}
  .header .meta {{ opacity: 0.75; font-size: 0.9rem; }}
  .sentiment-badge {{
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    background: {sentiment_color}; color: white; font-weight: bold;
    font-size: 0.85rem; margin-left: 12px;
  }}
  .container {{ max-width: 1100px; margin: 32px auto; padding: 0 24px; }}
  .content {{ background: white; padding: 40px; border-radius: 8px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
  h1 {{ color: #1a1a2e; border-bottom: 2px solid #e9ecef; padding-bottom: 8px; }}
  h2 {{ color: #2d3748; margin-top: 2rem; }}
  h3 {{ color: #4a5568; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 0.9rem; }}
  th {{ background: #1a1a2e; color: white; padding: 10px 12px; text-align: left; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #e9ecef; }}
  tr:hover td {{ background: #f8f9fa; }}
  blockquote {{ border-left: 4px solid #4299e1; padding-left: 16px;
    color: #4a5568; margin: 16px 0; font-style: italic; }}
  code {{ background: #f1f3f5; padding: 2px 6px; border-radius: 3px; font-size: 0.88em; }}
  a {{ color: #4299e1; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .footer {{ text-align: center; color: #6c757d; font-size: 0.8rem;
    margin: 32px 0 16px; padding-top: 16px; border-top: 1px solid #e9ecef; }}
</style>
</head>
<body>
<div class="header">
  <h1>{company_name} ({ticker})
    <span class="sentiment-badge">{sentiment_label}</span>
  </h1>
  <div class="meta">
    Sector: {sector} &nbsp;|&nbsp; Industry: {industry} &nbsp;|&nbsp; Generated: {run_date}
  </div>
</div>
<div class="container">
  <div class="content">
    {html_body}
  </div>
  <div class="footer">
    Generated by Company Deep-Dive Agent &nbsp;|&nbsp; {run_date} &nbsp;|&nbsp;
    Not financial advice.
  </div>
</div>
</body>
</html>"""
