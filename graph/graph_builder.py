"""
LangGraph graph assembly — wires all nodes into the research pipeline.

Architecture:
  orchestrator → [edgar, yfinance, news, wiki, valuation] (parallel)
               → merge → synthesis → renderer
"""

import logging

from langgraph.graph import END, StateGraph

from graph.nodes.edgar_agent import edgar_agent_node
from graph.nodes.merge_node import merge_node
from graph.nodes.news_agent import news_agent_node
from graph.nodes.orchestrator import orchestrator_node
from graph.nodes.renderer_node import renderer_node
from graph.nodes.synthesis_node import synthesis_node
from graph.nodes.valuation_agent import valuation_agent_node
from graph.nodes.wiki_agent import wiki_agent_node
from graph.nodes.yfinance_agent import yfinance_agent_node
from graph.state import GraphState

logger = logging.getLogger(__name__)


def build_graph():
    """
    Construct and compile the Company Deep-Dive Agent LangGraph.

    Returns a compiled CompiledGraph ready for `.invoke()`.
    """
    workflow = StateGraph(GraphState)

    # ── Register nodes ────────────────────────────────────────────────────────
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("edgar_agent", edgar_agent_node)
    workflow.add_node("yfinance_agent", yfinance_agent_node)
    workflow.add_node("news_agent", news_agent_node)
    workflow.add_node("wiki_agent", wiki_agent_node)
    workflow.add_node("valuation_agent", valuation_agent_node)
    workflow.add_node("merge", merge_node)
    workflow.add_node("synthesis", synthesis_node)
    workflow.add_node("renderer", renderer_node)

    # ── Entry point ───────────────────────────────────────────────────────────
    workflow.set_entry_point("orchestrator")

    # ── Fan-out: orchestrator → 5 parallel sub-agents ─────────────────────────
    workflow.add_edge("orchestrator", "edgar_agent")
    workflow.add_edge("orchestrator", "yfinance_agent")
    workflow.add_edge("orchestrator", "news_agent")
    workflow.add_edge("orchestrator", "wiki_agent")
    workflow.add_edge("orchestrator", "valuation_agent")

    # ── Fan-in: all 5 sub-agents → merge node ─────────────────────────────────
    # LangGraph runs these in parallel and waits for ALL to complete
    # before running the merge node (barrier synchronization).
    workflow.add_edge("edgar_agent", "merge")
    workflow.add_edge("yfinance_agent", "merge")
    workflow.add_edge("news_agent", "merge")
    workflow.add_edge("wiki_agent", "merge")
    workflow.add_edge("valuation_agent", "merge")

    # ── Linear pipeline after merge ───────────────────────────────────────────
    workflow.add_edge("merge", "synthesis")
    workflow.add_edge("synthesis", "renderer")
    workflow.add_edge("renderer", END)

    return workflow.compile()
