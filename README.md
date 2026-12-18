# GenAI Project: Chat and Agent App

A Streamlit chatbot that remembers the conversation and can call three tools
(a calculator, an order lookup and the current date/time). The model calls
and the tool loop are plain Python. No LLM framework is used.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit UI: sidebar settings, chat display, "New conversation", saving history |
| `agent.py` | Sends the whole message list to the model and runs the tool loop |
| `tools.py` | The three tools and their schemas (name, description, parameters) |
| `data/orders.json` | Small order "database" for the lookup tool (IDs A1001–A1005) |
| `tests/test_app.py` | Offline tests for the tools and the loop (uses a fake model) |
| `.env.example` | Settings template. Copy it to `.env`. `.env` itself is git-ignored |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Edit `.env` and pick a model. Any OpenAI-compatible server works:

* **Ollama (free, local):** install Ollama, run `ollama pull llama3.1`, and keep the default `.env` values.
* **Groq free tier / OpenAI:** uncomment that block and paste your key.

Use a model that supports tool calling (for example llama3.1, qwen2.5 or gpt-4o-mini).

```bash
streamlit run app.py
python -m unittest discover tests   # offline tests, no model needed
```

> On Windows, if the date tool reports "unknown timezone", run `pip install tzdata`.

## Running in Google Colab

Open `GenAI_Agent_App_Colab.ipynb` in Colab (*File → Upload notebook*) and run the
cells from top to bottom. The notebook writes all the project files itself, installs the
packages, sets up the model (Groq key from Colab Secrets, or Ollama on a GPU runtime),
and prints a public link to the running app.

## How each requirement is met

1. **Message list sent every turn.** `st.session_state.messages` holds dicts with
   roles `system`, `user` and `assistant` (plus `tool` for tool results).
   `run_agent()` passes the full list in every `chat.completions.create` call.
2. **Sidebar settings.** The system prompt (`text_area`, written into `messages[0]`
   on every rerun), temperature (`slider`) and max tokens (`number_input`).
3. **History kept.** Messages stay in `session_state` while the app runs and are
   saved to `chat_history.json` after each turn, so a page reload or restart
   keeps the conversation.
4. **New conversation.** The sidebar button resets the list to just the system prompt.
5. **Three tools**, each with a name, description and JSON-schema parameters in `TOOL_SCHEMAS`:
   * `calculator`: parses the expression with `ast` and allows only numbers,
     arithmetic operators and a whitelist of math functions. It never calls `eval()`,
     and it caps exponents so input like `9**9**9` cannot hang the app.
   * `lookup_order`: reads `data/orders.json` and returns one order by ID.
   * `get_current_datetime`: current date, time and weekday in any IANA timezone.

## The tool loop (agent.py)

1. Send `messages` and `tools=TOOL_SCHEMAS` to the model.
2. Append the assistant reply to `messages`.
3. If the reply has no `tool_calls`, it is the final answer, so return it.
4. Otherwise run each requested tool with `run_tool()` and append a `tool`
   message holding the matching `tool_call_id` and the JSON result. Then go back to step 1.
5. After 5 rounds, make one last call without tools to force a text answer.

The `openai` package only sends the HTTP request. The message list, the tool
dispatch and the loop are all written in this project.

## Example prompts

* "What is 17.5% of 2,340?"
* "What's the status of order A1002, and how many days until it arrives?"
* "What day of the week is it in Tokyo right now?"

## Credits

All code was written for this project. The `ast`-based safe calculator follows a
common Python pattern for evaluating arithmetic without `eval()`.
