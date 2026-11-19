from langgraph.graph import StateGraph, START, END

from core.state import DataPilotState
from agents.agent1_business_data.agent import run_agent1
from agents.agent2_analysis_planning.agent2 import run_agent2
from agents.agent3_analytics_ml.agent import run_agent3
from agents.agent4_report_insight.agent4 import run_agent4
from agents.agent5_memory_qa.agent import run_agent5
from core.routing import (guarded, route_after_agent1, route_after_agent2, route_after_agent3,
                          route_after_agent4, error_handler, clarification_handler)


def build_datapilot_graph():
    """Build the workflow: understanding -> planning -> analytics -> report -> memory."""
    builder = StateGraph(DataPilotState)
    for name, node in [("agent1", run_agent1), ("agent2", run_agent2), ("agent3", run_agent3), ("agent4", run_agent4), ("agent5", run_agent5)]:
        builder.add_node(name, guarded(node, name))
    builder.add_node("error_handler", error_handler)
    builder.add_node("clarification_handler", clarification_handler)
    builder.add_edge(START, "agent1")
    builder.add_conditional_edges("agent1", route_after_agent1, ["agent2", "error_handler"])
    builder.add_conditional_edges("agent2", route_after_agent2, ["agent3", "clarification_handler", "error_handler"])
    builder.add_conditional_edges("agent3", route_after_agent3, ["agent4", "error_handler"])
    builder.add_conditional_edges("agent4", route_after_agent4, ["agent5", "error_handler"])
    builder.add_edge("error_handler", END)
    builder.add_edge("clarification_handler", END)
    builder.add_edge("agent5", END)
    return builder.compile()
