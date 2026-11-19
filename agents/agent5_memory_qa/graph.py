"""Agent 5 has separate ingestion and query paths inside one private graph."""
from langgraph.graph import StateGraph, START, END
from core.agent5_state import MemoryQAState
from agents.agent5_memory_qa.nodes import (
    validate_input_node, prepare_memory_node, persist_memory_node,
    load_context_node, retrieve_node, answer_node, save_turn_node,
)


def build_memory_qa_graph():
    graph = StateGraph(MemoryQAState)
    for name, node in [("validate", validate_input_node), ("prepare", prepare_memory_node),
                       ("persist", persist_memory_node), ("load", load_context_node),
                       ("retrieve", retrieve_node), ("answer", answer_node), ("save", save_turn_node)]:
        graph.add_node(name, node)
    graph.add_edge(START, "validate")
    graph.add_conditional_edges("validate", lambda s: s["mode"], {"ingest": "prepare", "query": "load"})
    graph.add_edge("prepare", "persist")
    graph.add_edge("persist", END)
    graph.add_edge("load", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "save")
    graph.add_edge("save", END)
    return graph.compile()
