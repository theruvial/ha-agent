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

## Fast path and learned phrasings
Plain messages don't need the model. "Turn off the bed fan", "bed fan off", "set the purifier to 40%",
"turn it back on", "is the bedroom light on?", "what's the temperature in the bedroom?", timers and
simple sums are matched by rules (`ha_agent/fast.py`) and answered in well under a second. Anything
unclear goes to the model: two clauses ("…and…", "unless"), locks, covers, alarms and other risky
devices, unknown devices, and anything that fails.

When the model handles a plain command with one safe action, the agent remembers the phrasing
(`ha_agent/learn.py`). "kill the bed fan" → `homeassistant.turn_off` becomes the pattern
`kill {device}`. After the model has made the same choice twice, the pattern runs without it, for any
device ("kill the strip light"). Numbers taken from the message become `{n}`. A reply such as "no",
"wrong" or "I meant…" straight after a learned action drops that pattern. Patterns are kept in
`learned.json` in `HA_AGENT_DATA_DIR`, which you can read, edit or delete.
`HA_AGENT_FAST_PATH=0` turns the rules off, and `HA_AGENT_LEARN=0` turns learning off. Both can also be
passed to the constructor as `fast_path` and `learn_phrases`.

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
