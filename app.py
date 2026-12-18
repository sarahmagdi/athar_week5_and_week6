"""Streamlit chat app with an agent that can call tools.

Run with:  streamlit run app.py
"""

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from agent import run_agent

load_dotenv()  # reads API_KEY, BASE_URL and MODEL from .env

API_KEY = os.getenv("API_KEY", "ollama")  # Ollama ignores the key, but the client needs one
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("MODEL", "llama3.1")
HISTORY_FILE = Path(__file__).parent / "chat_history.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the calculator for any arithmetic, "
    "lookup_order for questions about orders, and get_current_datetime for "
    "anything about today's date or the time. Keep answers short."
)


# --- history helpers --------------------------------------------------------
def load_history() -> list:
    """Load the saved conversation, so it survives a page reload or restart."""
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data and data[0].get("role") == "system":
                return data
        except (json.JSONDecodeError, AttributeError):
            pass
    return [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]


def save_history(messages: list) -> None:
    HISTORY_FILE.write_text(json.dumps(messages, indent=2), encoding="utf-8")


# --- page setup and state ---------------------------------------------------
st.set_page_config(page_title="Agent Chat", page_icon="🤖")
st.title("🤖 Agent Chat")
st.caption(f"Model: `{MODEL}` · Endpoint: `{BASE_URL}`")

# st.session_state keeps values between reruns of this script.
if "messages" not in st.session_state:
    st.session_state.messages = load_history()
messages = st.session_state.messages


# --- sidebar settings -------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area(
        "System prompt", value=messages[0]["content"], height=180
    )
    temperature = st.slider("Temperature", 0.0, 2.0, 0.3, 0.1)
    max_tokens = st.number_input("Max tokens", min_value=16, max_value=8192,
                                 value=512, step=16)

    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.messages = [{"role": "system", "content": system_prompt}]
        save_history(st.session_state.messages)
        st.rerun()

    st.divider()
    st.markdown(
        "**Tools:** `calculator`, `lookup_order` (IDs A1001–A1005), "
        "`get_current_datetime`"
    )

# The first message is always the system prompt; keep it in sync with the sidebar.
messages[0]["content"] = system_prompt


# --- show the conversation --------------------------------------------------
def show_message(msg: dict) -> None:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            for call in msg.get("tool_calls", []):
                fn = call["function"]
                st.caption(f"🔧 Calling `{fn['name']}` with `{fn['arguments']}`")
            if msg["content"]:
                st.markdown(msg["content"])
    elif msg["role"] == "tool":
        with st.chat_message("assistant", avatar="🛠️"):
            with st.expander(f"Result from `{msg.get('name', 'tool')}`"):
                st.code(msg["content"], language="json")


for m in messages[1:]:  # skip the system prompt
    show_message(m)


# --- handle a new user message ----------------------------------------------
if prompt := st.chat_input("Ask something..."):
    messages.append({"role": "user", "content": prompt})
    show_message(messages[-1])

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    start = len(messages)
    try:
        with st.spinner("Thinking..."):
            run_agent(client, MODEL, messages, temperature, int(max_tokens))
    except OpenAIError as exc:
        messages.pop()  # drop the user turn that failed so history stays valid
        st.error(f"Model request failed: {exc}")
    else:
        for m in messages[start:]:  # show the new assistant/tool messages
            show_message(m)
        save_history(messages)
