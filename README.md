# ha-agent

A small Home Assistant agent for local Qwen3.5-4B (via Ollama). Instead of 45 big MCP tools,
the model sees three:

- `status(target)`: short state lines for a device or area
- `find(what)`: searches every HA action and returns the top 5 as one plain line each
- `use(action, target, options)`: runs any action, with forgiving device-name matching
  and error messages that tell the model how to fix its call

Risky actions (restart, unlock, open covers, add-ons, backups, updates) wait for confirmation.

## Run it
```powershell
$env:HA_TOKEN = "<long-lived token from your HA profile → Security>"
.venv\Scripts\python -m ha_agent
```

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
