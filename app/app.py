from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from csv_to_db import csv_to_sqlite
from utils import (
    build_runtime_context,
    get_sample_rows_text,
    load_data_dictionary,
    sanitize_table_name,
    save_data_dictionary,
    sqlite_schema,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_DICTIONARY_PATH = DATA_DIR / "data_dictionary.json"
DEFAULT_MODEL = (os.getenv("NVIDIA_MODEL") or "meta/llama-3.3-70b-instruct").strip()

st.set_page_config(page_title="Agentic Manufacturing Data Analysis - NVIDIA", layout="wide")

css_path = BASE_DIR / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.title("🏭 Agentic Manufacturing Data Analysis")
st.caption("NVIDIA-only manufacturing data agent with clarification, confidence, repair, and provenance layers enabled.")

with st.sidebar:
    st.header("Model")
    selected_model = st.text_input("NVIDIA model", value=DEFAULT_MODEL)
    os.environ["NVIDIA_MODEL"] = selected_model
    st.markdown("Using the NVIDIA endpoint model for all chat and tool decisions.")

DEFAULT_STATE: Dict[str, Any] = {
    "agent": None,
    "active_db": None,
    "active_csv": None,
    "runtime_context": "",
    "chat_history": [],
    "selected_csv": None,
    "selected_model": selected_model,
}
for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_loaded_agent() -> None:
    agent = st.session_state.get("agent")
    if agent is not None:
        try:
            agent.clear()
        except Exception:
            pass
    st.session_state["agent"] = None
    st.session_state["active_db"] = None
    st.session_state["active_csv"] = None
    st.session_state["runtime_context"] = ""
    st.session_state["chat_history"] = []


def initialize_agent(csv_name: str, data_dictionary: Dict[str, Any]) -> None:
    file_info = data_dictionary.get(csv_name, {})
    db_path = file_info.get("db_path")
    if not db_path or not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found for {csv_name}")

    description = file_info.get("description_full", "")
    schema_text = sqlite_schema(db_path)
    sample_rows_text = get_sample_rows_text(db_path, limit=3)
    runtime_context = build_runtime_context(description, schema_text, sample_rows_text)

    from agent import Agent

    clear_loaded_agent()
    st.session_state["agent"] = Agent(db_path=db_path, runtime_context=runtime_context)
    st.session_state["active_db"] = db_path
    st.session_state["active_csv"] = csv_name
    st.session_state["runtime_context"] = runtime_context
    st.session_state["chat_history"] = []
    st.session_state["selected_model"] = selected_model


def render_debug(debug: Dict[str, Any]) -> None:
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        if debug.get(phase):
            st.json({phase: debug.get(phase)})
    if debug.get("confidence"):
        st.json({"confidence": debug.get("confidence")})
    if debug.get("provenance"):
        st.json({"provenance": debug.get("provenance")})
    if debug.get("sql"):
        st.code(debug.get("sql"), language="sql")
    if debug.get("sql_error"):
        st.error(debug.get("sql_error"))
    if debug.get("tool_outputs"):
        st.json(debug.get("tool_outputs"))


def agent_matches_current_selection(data_dictionary: Dict[str, Any], selected_csv: str | None) -> bool:
    if not selected_csv:
        return False
    expected_db = data_dictionary.get(selected_csv, {}).get("db_path")
    return (
        st.session_state.get("agent") is not None
        and st.session_state.get("active_csv") == selected_csv
        and st.session_state.get("active_db") == expected_db
        and st.session_state.get("selected_model") == selected_model
    )


tabs = st.tabs(["📂 Data Management", "🤖 Q&A"])
data_dictionary = load_data_dictionary(str(DATA_DICTIONARY_PATH))

with tabs[0]:
    st.header("Upload and Manage Data")
    uploaded_files = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True)
    if uploaded_files:
        for uploaded in uploaded_files:
            csv_path = DATA_DIR / uploaded.name
            csv_path.write_bytes(uploaded.getbuffer())
            table_name = sanitize_table_name(Path(uploaded.name).stem)
            db_path = DATA_DIR / f"{table_name}.db"
            resolved_table = csv_to_sqlite(str(csv_path), str(db_path), table_name=table_name)
            data_dictionary.setdefault(uploaded.name, {})
            data_dictionary[uploaded.name]["table_name"] = resolved_table
            data_dictionary[uploaded.name]["db_path"] = str(db_path)
            data_dictionary[uploaded.name].setdefault("description_full", "")
        save_data_dictionary(str(DATA_DICTIONARY_PATH), data_dictionary)
        st.success("CSV file(s) uploaded and converted to SQLite successfully.")

    available_csvs = sorted([p.name for p in DATA_DIR.glob("*.csv")])
    if not available_csvs:
        st.info("No CSV files uploaded yet.")
    else:
        selected_csv = st.selectbox(
            "Select dataset",
            options=available_csvs,
            index=(available_csvs.index(st.session_state["selected_csv"]) if st.session_state["selected_csv"] in available_csvs else 0),
        )
        st.session_state["selected_csv"] = selected_csv

        csv_path = DATA_DIR / selected_csv
        df = pd.read_csv(csv_path)
        st.subheader("Dataset preview")
        st.dataframe(df.head(10), use_container_width=True)

        current_description = data_dictionary.get(selected_csv, {}).get("description_full", "")
        new_description = st.text_area(
            "Dataset description",
            value=current_description,
            height=160,
            help="This description helps the model understand the dataset. It is not a QA answer file.",
        )
        data_dictionary.setdefault(selected_csv, {})
        data_dictionary[selected_csv]["description_full"] = new_description

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Save Description"):
                save_data_dictionary(str(DATA_DICTIONARY_PATH), data_dictionary)
                st.success("Dataset description saved.")
        with col2:
            if st.button("Load Dataset into Agent"):
                save_data_dictionary(str(DATA_DICTIONARY_PATH), data_dictionary)
                try:
                    initialize_agent(selected_csv, data_dictionary)
                    st.success(f"Agent initialized for {selected_csv}")
                except Exception as exc:
                    st.error(f"Failed to initialize agent: {exc}")
        with col3:
            if st.button("Unload Agent"):
                clear_loaded_agent()
                st.success("Agent cleared from memory.")

with tabs[1]:
    st.header("Ask Questions About the Selected Dataset")
    selected_csv = st.session_state.get("selected_csv")
    if not selected_csv:
        st.info("Please upload and select a CSV file first.")
    elif not agent_matches_current_selection(data_dictionary, selected_csv):
        st.warning("Agent is not ready for this dataset/model yet. Go to Data Management and click 'Load Dataset into Agent'.")
    else:
        st.success(f"Agent ready for {st.session_state.get('active_csv')} using model {st.session_state.get('selected_model')}")
        with st.expander("Runtime context sent to the model"):
            st.text(st.session_state.get("runtime_context", ""))

        for item in st.session_state["chat_history"]:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])
                for fig in item.get("charts", []) or []:
                    st.plotly_chart(fig, use_container_width=True)
                if item.get("debug"):
                    with st.expander("Debug"):
                        render_debug(item["debug"])

        prompt = st.chat_input("Ask a question about your data...")
        if prompt:
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.spinner("Thinking..."):
                try:
                    answer_text, charts, debug = st.session_state["agent"].answer(prompt)
                except Exception as exc:
                    answer_text = f"Error while processing the request: {exc}"
                    charts = []
                    debug = {"phase2": {"status": "runtime_error", "error": str(exc)}}
            assistant_item = {"role": "assistant", "content": answer_text, "charts": charts, "debug": debug}
            st.session_state["chat_history"].append(assistant_item)
            with st.chat_message("assistant"):
                st.markdown(answer_text)
                for fig in charts:
                    st.plotly_chart(fig, use_container_width=True)
                with st.expander("Debug"):
                    render_debug(debug)

        if st.button("Clear Chat"):
            st.session_state["chat_history"] = []
            if st.session_state.get("agent") is not None:
                st.session_state["agent"].clear()
            st.rerun()


     