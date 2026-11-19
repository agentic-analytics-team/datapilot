"""Section 7: persistent, cited follow-up Q&A for the current analysis."""
import json
import uuid
from typing import Any
import streamlit as st
from agents.agent5_memory_qa.agent import ask_agent5, get_conversation


def render_answer(response: dict[str, Any]) -> None:
    # Plain text keeps source excerpts and untrusted document markup inert.
    st.text(response.get("answer", ""))
    status = str(response.get("status", "error"))
    st.caption(status.replace("_", " ").title())
    citations = response.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for citation in citations:
                st.caption(f"{citation.get('section', 'Evidence')} · Run {citation.get('run_id', '')}")
                st.text(citation.get("snippet", ""))
            if response.get("numbers_verified"):
                st.caption("Answer excerpts match the saved sources. This does not validate the underlying analysis.")
    warnings = (response.get("run_metadata") or {}).get("warnings") or []
    if warnings:
        with st.expander("Limitations for this answer"):
            for warning in warnings:
                st.text(str(warning))


def render_agent5_results(final_state: dict[str, Any]) -> None:
    st.header("7. Agent 5 - Memory and follow-up questions")
    memory = final_state.get("memory_results") or {}
    if memory.get("status") != "ready":
        message = memory.get("message") or "Run an analysis to enable questions about its results."
        if memory.get("status") == "error":
            st.error(message)
        else:
            st.info(message)
        return
    info = memory.get("index") or {}
    run_id = info.get("run_id")
    token = final_state.get("memory_access_token")
    if not run_id or not token:
        st.info("This saved result needs to be indexed in the current session before Q&A is available.")
        return
    st.caption(f"Memory ready · {info.get('n_chunks', 0)} evidence excerpts · {info.get('n_facts', 0)} numeric facts")
    st.caption("Ask about this analysis's findings, metrics, forecasts or recommendations. Answers use saved evidence; new calculations need a new analysis.")
    owned = st.session_state.setdefault("agent5_owned_runs", {})
    owned[run_id] = {"token": token, "question": final_state.get("business_question") or run_id}
    options = ["current", *[identifier for identifier in owned if identifier != run_id]]
    comparison = "current"
    if len(options) > 1:
        comparison = st.selectbox("Compare with another analysis", options,
                                  format_func=lambda value: "Current analysis only" if value == "current" else str(owned[value]["question"])[:100],
                                  key=f"agent5_comparison_{run_id}")
        if comparison not in options:
            st.error("Select an analysis from this browser session.")
            return
    additional = {comparison: owned[comparison]["token"]} if comparison != "current" else {}
    key = f"agent5_session_{run_id}_{comparison}"
    if key not in st.session_state:
        st.session_state[key] = uuid.uuid4().hex
    session_id = st.session_state[key]
    try:
        history = get_conversation(run_id, token, session_id)
    except Exception:
        st.error("Agent 5 could not load this conversation. The analysis and report are still available above.")
        return
    with st.container():
        for turn in history:
            with st.chat_message("user"):
                st.text(turn["question"])
            with st.chat_message("assistant"):
                render_answer(turn["response"])
        question = st.chat_input("Ask about the current analysis", key=f"agent5_question_{run_id}",
                                 max_chars=2000, submit_mode="disable")
        if question:
            with st.chat_message("user"):
                st.text(question)
            with st.chat_message("assistant"):
                with st.spinner("Finding supporting evidence..."):
                    response = ask_agent5(question, run_id, token, session_id, additional_runs=additional)
                render_answer(response)
            if response.get("status") != "error":
                history.append({"question": question, "response": response, "turn_id": response.get("turn_id")})
        final_state["conversation_memory"] = history
    if history:
        st.download_button("Download this conversation", data=json.dumps(history, indent=2, ensure_ascii=False),
                           file_name=f"{run_id}_conversation.json", mime="application/json", on_click="ignore",
                           key=f"agent5_download_{run_id}")
