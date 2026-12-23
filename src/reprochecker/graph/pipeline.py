"""Project-level graph.

    START -> build_query -> review -> scopus_search -> review -> screen_abstracts -> review
          -> acquire_fulltext -> review -> analyze_papers -> review -> check_links -> review
          -> research_datasets -> review
          -> assess_description -> review -> assess_papers -> review -> export -> review -> finish -> END

Each gate routes to the next stage (approve), back to its stage (rerun) or to
END (abort). `start_at` in the input state starts the graph at a later stage;
it is used to continue a finished run when stages have been added since.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes, paper_nodes
from .gates import gate_name, make_gate
from .state import RunState

# (stage name, node function), in order. The gate after each stage routes to the next one.
PIPELINE = [
    ("build_query", nodes.build_query),
    ("scopus_search", nodes.scopus_search),
    ("screen_abstracts", paper_nodes.screen_abstracts),
    ("acquire_fulltext", paper_nodes.acquire_fulltext),
    ("analyze_papers", paper_nodes.analyze_papers),
    ("check_links", paper_nodes.check_links),
    ("research_datasets", paper_nodes.research_datasets),
    ("assess_description", paper_nodes.assess_description),
    ("assess_papers", paper_nodes.assess_papers),
    ("export", paper_nodes.export),
]
STAGE_NAMES = [s for s, _ in PIPELINE]


def _entry(state: RunState) -> str:
    start = state.get("start_at")
    return start if start in STAGE_NAMES else STAGE_NAMES[0]


def build_graph(checkpointer=None):
    g = StateGraph(RunState)
    for i, (stage, fn) in enumerate(PIPELINE):
        next_node = STAGE_NAMES[i + 1] if i + 1 < len(STAGE_NAMES) else "finish"
        g.add_node(stage, fn)
        g.add_node(gate_name(stage), make_gate(stage, next_node), destinations=(next_node, stage, END))
        g.add_edge(stage, gate_name(stage))
    g.add_node("finish", nodes.finish)
    g.add_conditional_edges(START, _entry, STAGE_NAMES)
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
