#!/usr/bin/env python3
"""
Company Deep-Dive Agent — CLI entry point.

Usage:
  python main.py --ticker MSFT
  python main.py --ticker AAPL --llm anthropic --model claude-sonnet-4-20250514
  python main.py --ticker TSLA --no-cache
  python main.py --ticker NVDA --output-dir ~/research/reports
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Load .env before importing anything that reads env vars
load_dotenv()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quieten noisy third-party loggers unless in debug mode
    if not verbose:
        for noisy in ["httpx", "httpcore", "urllib3", "yfinance", "peewee"]:
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _patch_config(llm_provider: str | None, model: str | None, output_dir: str | None) -> None:
    """Override config.yaml values from CLI args (in-memory patch via env vars)."""
    if llm_provider:
        os.environ["DEEP_DIVE_LLM_PROVIDER"] = llm_provider
    if model:
        os.environ["DEEP_DIVE_LLM_MODEL"] = model
    if output_dir:
        os.environ["DEEP_DIVE_OUTPUT_DIR"] = output_dir


def _get_llm_info() -> tuple[str, str, str]:
    """
    Read the active LLM provider, model name, and API key status from config +
    env overrides.  Returns (provider, model, key_status_line).
    """
    import yaml

    try:
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    llm_cfg = cfg.get("llm", {})
    provider = os.getenv("DEEP_DIVE_LLM_PROVIDER") or llm_cfg.get("provider", "openai")
    model    = os.getenv("DEEP_DIVE_LLM_MODEL")    or llm_cfg.get("model",    "gpt-4o")

    _key_env = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    env_var  = _key_env.get(provider)

    if env_var is None:                          # e.g. Ollama — no key needed
        key_status = ("local (no API key needed)", "local (no API key needed)")
    else:
        key_val = os.getenv(env_var, "")
        if key_val:
            masked = key_val[:10] + "..." if len(key_val) > 10 else key_val
            # (rich_markup, plain_text)
            key_status = (
                f"[green]SET[/green]  {env_var}={masked}",
                f"SET  {env_var}={masked}",
            )
        else:
            key_status = (
                f"[red]MISSING[/red]  {env_var} not set — add it to .env",
                f"MISSING  {env_var} not set — add it to .env",
            )

    # key_status is a (rich_markup, plain_text) tuple
    return provider, model, key_status


def _print_banner(ticker: str) -> None:
    provider, model, key_status = _get_llm_info()
    key_rich, key_plain = key_status
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        console.print(
            Panel(
                f"[bold cyan]Company Deep-Dive Agent[/bold cyan]\n"
                f"Researching: [bold yellow]{ticker}[/bold yellow]\n\n"
                f"[dim]LLM:[/dim]  [green]{provider}[/green] / [green]{model}[/green]\n"
                f"[dim]Key:[/dim]  {key_rich}\n\n"
                f"Starting parallel sub-agents: EDGAR · yFinance · News · Wikipedia · Valuation",
                border_style="cyan",
            )
        )
    except (ImportError, Exception):
        print(
            f"\n[*] Company Deep-Dive Agent -- Researching: {ticker}\n"
            f"   LLM : {provider} / {model}\n"
            f"   Key : {key_plain}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a comprehensive investment research brief for any stock ticker.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --ticker MSFT
  python main.py --ticker AAPL --llm anthropic --model claude-sonnet-4-20250514
  python main.py --ticker TSLA --no-cache
  python main.py --ticker NVDA --output-dir ~/research/reports --verbose
        """,
    )

    parser.add_argument(
        "--ticker",
        required=True,
        metavar="SYMBOL",
        help="Stock ticker symbol (e.g. MSFT, AAPL, TSLA)",
    )
    parser.add_argument(
        "--llm",
        default=None,
        metavar="PROVIDER",
        choices=["openai", "anthropic", "ollama"],
        help="LLM provider override: openai | anthropic | ollama",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL_NAME",
        help="Model name override (e.g. gpt-4o, claude-sonnet-4-20250514)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip cache — force re-fetch of all data sources",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="PATH",
        help="Output directory for generated reports (default: ./output)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )

    args = parser.parse_args()

    _setup_logging(args.verbose)
    _patch_config(args.llm, args.model, args.output_dir)

    ticker = args.ticker.upper().strip()
    _print_banner(ticker)

    # ── Handle --no-cache: nuke the cache dir for this ticker ────────────────
    if args.no_cache:
        from datetime import datetime, timezone
        import shutil

        date_slug = datetime.now(timezone.utc).strftime("%Y%m%d")
        cache_path = Path("cache") / f"{ticker}_{date_slug}"
        if cache_path.exists():
            shutil.rmtree(cache_path)
            logging.getLogger(__name__).info("Cache cleared: %s", cache_path)

    # ── Override output dir in config if CLI flag provided ────────────────────
    if args.output_dir:
        _patch_output_dir_in_config(args.output_dir)

    # ── Build and run the graph ───────────────────────────────────────────────
    try:
        from graph.graph_builder import build_graph

        graph = build_graph()
    except Exception as exc:
        print(f"\n❌ Failed to build agent graph: {exc}\n")
        sys.exit(1)

    initial_state = {
        "ticker": ticker,
        "company_name": "",
        "cik": "",
        "sector": "",
        "industry": "",
        "country": "",
        "edgar_data": None,
        "yfinance_data": None,
        "news_data": None,
        "wiki_data": None,
        "valuation_data": None,
        "research_brief": None,
        "errors": [],
        "cache_dir": "",
        "run_timestamp": "",
    }

    start_time = time.time()

    try:
        result = graph.invoke(initial_state)
    except SystemExit:
        # Propagate clean exits from orchestrator (invalid ticker)
        raise
    except RuntimeError as exc:
        print(f"\n❌ Research failed: {exc}\n")
        sys.exit(1)
    except Exception as exc:
        logging.getLogger(__name__).exception("Unexpected error during graph execution")
        print(f"\n❌ Unexpected error: {exc}\n")
        sys.exit(1)

    elapsed = time.time() - start_time

    # Report any non-fatal errors
    errors = result.get("errors", [])
    if errors:
        try:
            from rich.console import Console

            console = Console(stderr=True)
            console.print(f"\n[yellow]⚠️  Non-fatal warnings ({len(errors)}):[/yellow]")
            for err in errors:
                console.print(f"  [dim]{err}[/dim]")
        except ImportError:
            print(f"\n⚠️  {len(errors)} non-fatal warning(s) — run with --verbose for details")

    try:
        from rich.console import Console

        Console().print(f"\n[dim]Total runtime: {elapsed:.1f}s[/dim]")
    except ImportError:
        print(f"\nTotal runtime: {elapsed:.1f}s")


def _patch_output_dir_in_config(output_dir: str) -> None:
    """
    Temporarily override the output directory by setting an env var
    that renderer_node checks.
    """
    os.environ["DEEP_DIVE_OUTPUT_DIR"] = str(Path(output_dir).expanduser().resolve())


if __name__ == "__main__":
    main()
