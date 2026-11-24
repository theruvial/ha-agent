"""Shared test helpers: a fake Home Assistant (no network) and a scripted fake Ollama."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HA_TOKEN", "fake")

import fake_ha  # noqa: E402
from ha_agent import HAAgent, HAError  # noqa: E402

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
    """Stands in for HAAgent._ollama. Each queued reply is a message dict, or a callable
    (messages, mode) -> dict. When the queue runs out it answers "ok"."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[tuple[list[dict], object]] = []

    async def __call__(self, messages, think, mode):
        self.requests.append((copy.deepcopy(messages), mode))
        r = self.replies.pop(0) if self.replies else {"role": "assistant", "content": "ok"}
        return r(messages, mode) if callable(r) else r


def tool(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def calls(*tool_calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": list(tool_calls)}


def say(text):
    return {"role": "assistant", "content": text}


async def make_agent(*replies, **kwargs) -> tuple[HAAgent, FakeHA, FakeOllama]:
    agent = HAAgent(ha_token="fake", **kwargs)
    fake = FakeHA()
    agent.ha = fake
    agent.home.ha = fake
    await agent.start()
    agent.settle_seconds, agent.settle_poll = 0.3, 0.05
    ollama = FakeOllama(*replies)
    agent._ollama = ollama
    return agent, fake, ollama
