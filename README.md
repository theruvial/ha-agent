# Golurk-Agent

The Python package is still `ha_agent` (and the pip name `ha-agent`), so existing imports and installs keep working.

A small Home Assistant agent for a local Qwen model, served by Strata (OpenAI-compatible) or Ollama. Instead of 45 big MCP tools,
the model sees three:

- `status(target)`: short state lines for a device or area
- `find(what)`: searches every HA action and returns the top 5 as one plain line each
- `use(action, target, options)`: runs any action, with forgiving device-name matching
  and error messages that tell the model how to fix its call

Risky actions (restart, unlock, open covers, add-ons, backups, updates) wait for confirmation.

Built on LangChain: `create_agent` runs the tool loop with `ChatOpenAI` against Strata (or `ChatOllama`), validates tool arguments
and caps tool calls (`ToolCallLimitMiddleware`). One agent per mode (general / code, see
`ha_agent/modes.py`; general sends only the smart-home tools plus `load_tools`, and lists
the other tool groups in its prompt until a conversation loads them), tool schemas in `ha_agent/tools.py`. The house-specific parts stay in
`ha_agent/agent.py`: device lookup, confirmation, not repeating an action, and waiting for a
device to report its new state before telling the model what happened.

## Run it
```powershell
$env:HA_TOKEN = "<long-lived token from your HA profile → Security>"
.venv\Scripts\python -m ha_agent
```

## Notes and document search
General mode remembers things across conversations (`save_note`, `search_notes`, `delete_note`)
and can search a folder of your own files (`search_docs`). Both match by meaning, using
`nomic-embed-text` in Ollama on the CPU, so the graphics card stays free for Strata:
```powershell
ollama pull nomic-embed-text
$env:HA_AGENT_DOCS_DIR = "C:\Users\you\Documents\Manuals"   # optional
```
Notes and the document index are JSON files in `~/.golurk-agent` (`HA_AGENT_DATA_DIR`). Changed
files are re-indexed at most once a minute, when a search runs.

## Timers
"Set a 10 minute timer for the pasta", "timer at 1730", "how long left?", "cancel the pasta".
The host passes `HAAgent(on_timer=...)`, an `async (conversation_id, text)` function that delivers the
alert (the terminal prints it). Timers are saved in `HA_AGENT_DATA_DIR` and survive a restart.

## Test without touching the house
Unit tests (fake HA, fake Ollama, no network):
```powershell
py -3.14 -m unittest discover -s tests
```
End-to-end with the real local model and a fake HA:
```powershell
.venv\Scripts\python tests\fake_ha.py
```

Discord integration: see [COG_GUIDE.md](COG_GUIDE.md).
