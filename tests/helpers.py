"""Shared test helpers: a fake Home Assistant (no network) and a scripted fake Ollama."""
import copy
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HA_TOKEN", "fake")

import fake_ha  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from ha_agent import HAAgent, HAError  # noqa: E402
from ha_agent.memory import EmbedError  # noqa: E402
from ha_agent.modes import SEARCH_TOOLS  # noqa: E402

_TEST_DATA = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

T = {"target": {"entity": {}}}
EXTRA_SERVICES = [
    {"domain": "lock", "services": {
        "unlock": {"name": "Unlock", "description": "Unlocks a lock.", **T},
        "lock": {"name": "Lock", "description": "Locks a lock.", **T}}},
    {"domain": "cover", "services": {
        "open_cover": {"name": "Open", "description": "Opens a cover.", **T},
        "close_cover": {"name": "Close", "description": "Closes a cover.", **T},
        "toggle": {"name": "Toggle", "description": "Toggles a cover open/closed.", **T}}},
]
EXTRA_STATES = [
    fake_ha.st("lock.front_door", "locked", "Front Door"),
    fake_ha.st("cover.garage_door", "closed", "Garage Door"),
]


class FakeHA:
    """Like tests/fake_ha.FakeHA but with its own copy of the states, so tests don't leak."""

    def __init__(self):
        self.states_list = copy.deepcopy(fake_ha.STATES) + copy.deepcopy(EXTRA_STATES)
        self.services_list = copy.deepcopy(fake_ha.SERVICES) + copy.deepcopy(EXTRA_SERVICES)
        self.calls: list[tuple[str, list, dict]] = []
        self.fail_states = False

    async def states(self):
        if self.fail_states:
            raise HAError("could not reach Home Assistant: fake outage")
        return self.states_list

    async def services(self):
        return self.services_list

    async def areas(self):
        return fake_ha.AREAS

    async def close(self):
        pass

    async def call(self, domain, service, data, want_response=False):
        self.calls.append((f"{domain}.{service}", sorted(data.get("entity_id", [])),
                           {k: v for k, v in data.items() if k != "entity_id"}))
        on = {"turn_on": "on", "turn_off": "off"}.get(service)
        for s in self.states_list:
            if on and s["entity_id"] in data.get("entity_id", []):
                s["state"] = on
        return []


class FakeOllama:
    """Scripted stand-in for Qwen: makes LangChain chat models that answer from one shared queue.

    Each queued reply is an Ollama-style message dict (see tool/calls/say below). When the queue
    runs out it answers "ok". `requests` records (messages as dicts, request) per model call,
    where request.tools is the list of tool names offered and request.mode the mode's name.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[tuple[list[dict], object]] = []

    def model(self, mode, think):
        return _FakeChat(owner=self, mode_name=mode.name)

    def next(self, messages, mode_name, tools):
        self.requests.append(([_as_dict(m) for m in messages],
                              types.SimpleNamespace(mode=mode_name, tools=tools)))
        r = self.replies.pop(0) if self.replies else {"role": "assistant", "content": "ok"}
        return _as_ai(r)


class _FakeChat(BaseChatModel):
    owner: object
    mode_name: str
    tools: list = []

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools": [getattr(t, "name", None) or t["function"]["name"]
                                                 for t in tools]})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.owner.next(messages, self.mode_name, self.tools)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _as_dict(m) -> dict:
    role = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}[m.type]
    return {"role": role, "content": m.content, **({"name": m.name} if role == "tool" else {})}


def _as_ai(r: dict) -> AIMessage:
    good, bad = [], []
    for i, c in enumerate(r.get("tool_calls") or []):
        fn, cid = c["function"], f"call_{id(r)}_{i}"
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        if isinstance(args, dict):
            good.append({"name": fn["name"], "args": args, "id": cid})
        else:   # what ChatOllama reports for arguments that aren't a JSON object
            bad.append({"name": fn["name"], "args": str(fn.get("arguments")), "id": cid, "error": "bad args"})
    return AIMessage(r.get("content", ""), tool_calls=good, invalid_tool_calls=bad,
                     additional_kwargs={"reasoning_content": r["thinking"]} if r.get("thinking") else {})


def tool(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def calls(*tool_calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": list(tool_calls)}


def discover(name, *, action=None):
    search = next(group for group, names in SEARCH_TOOLS.items() if name in names)
    return calls(tool(search, query=action or name))


def say(text):
    return {"role": "assistant", "content": text}


async def make_agent(*replies, **kwargs) -> tuple[HAAgent, FakeHA, FakeOllama]:
    # Most tests are about the model's tool loop; the fast path would answer their plain commands
    # first. test_fast.py turns it on.
    kwargs.setdefault("fast_path", False)
    kwargs.setdefault("data_dir", Path(_TEST_DATA.name) / uuid4().hex)
    agent = HAAgent(ha_token="fake", **kwargs)

    async def offline(texts, kind):
        raise EmbedError("the embedding server is disabled in this test")

    agent.embedder.embed = offline
    fake = FakeHA()
    agent.ha = fake
    agent.home.ha = fake
    await agent.start()
    agent.settle_seconds, agent.settle_poll = 0.3, 0.05
    ollama = FakeOllama(*replies)
    agent._make_model = ollama.model
    return agent, fake, ollama
