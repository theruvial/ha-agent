# Golurk-Agent

The Python package is still `ha_agent` (and the pip name `ha-agent`), so existing imports and installs keep working.

A Home Assistant agent for a local Qwen model served by Strata (OpenAI-compatible) or
Ollama. Common requests use rules. For other requests, the model can discover tools
through `search_home`, `search_file_tools`, and `search_assistant`. Discovered tools are
available for the current request. Risky Home Assistant actions still require confirmation.

## Run it
```powershell
$env:HA_TOKEN = "<long-lived token from your HA profile → Security>"
.venv\Scripts\python -m ha_agent
```

## Memory and document search

The agent saves things you ask it to remember and can also save important facts, decisions,
and standing preferences you mention. It can recall those memories and older exchanges
after a restart. Notes, conversation history, and the optional
document index live in `HA_AGENT_DATA_DIR` (default `~/.golurk-agent`). Semantic search
uses `nomic-embed-text` in local Ollama by default.

```powershell
ollama pull nomic-embed-text
$env:HA_AGENT_DOCS_DIR = "C:\Users\you\Documents\Manuals"   # optional
```

## Files and Discord

File tools work in a conversation-specific workspace. To authorize access to another
folder for a Discord user, configure `HA_AGENT_FOLDER_GRANTS` on the agent host.
The [Discord cog guide](COG_GUIDE.md#cog-upgrade) covers grants, message attachments,
downloadable file replies, and memory scopes.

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
