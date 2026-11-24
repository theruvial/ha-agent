"""The agent: modes (general / home / code), tiny prompts, and a tool loop over Ollama."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Awaitable, Callable

import aiohttp

from . import web
from .catalog import Catalog
from .ha import HAClient, HAError
from .home import Home
from .modes import DEFAULT_MODE, MODES, Mode, route

# Actions that change physical security or HA itself: the agent asks before running them.
CONFIRM_ACTIONS = {
    "lock.unlock", "lock.open", "alarm_control_panel.alarm_disarm",
    "homeassistant.restart", "homeassistant.stop", "homeassistant.reload_all",
    "cover.open_cover", "cover.toggle", "cover.set_cover_position",  # garage doors are covers
}
CONFIRM_DOMAINS = {"hassio", "backup", "update", "recorder", "system_log"}
# The generic homeassistant.turn_on/toggle can open a cover or unlock a lock, so those ask too
# when any target is in one of these domains. (turn_off only closes/locks, so it doesn't ask.)
GENERIC_OPENERS = {"homeassistant.turn_on", "homeassistant.toggle"}
SECURITY_DOMAINS = {"lock", "cover", "alarm_control_panel"}

CLIP_CHARS = 800    # longer assistant answers are clipped in history (see _clip)

ConfirmFn = Callable[[str], Awaitable[bool]]
log = logging.getLogger(__name__)


@dataclass
class ActionRecord:
    action: str
    targets: list[str]
    options: dict
    ok: bool
    result: str


@dataclass
class Reply:
    text: str
    actions: list[ActionRecord] = field(default_factory=list)
    tool_calls: int = 0
    seconds: float = 0.0
    thought: bool = False          # whether thinking was on for this reply
    thinking: str = ""             # the model's reasoning, if it thought (not part of `text`)
    mode: str = ""                 # mode that produced the answer: "general" | "home" | "code"
    routed_by: str = ""            # how general mode picked it: "keywords" | "model" | "" (not routed)


async def _deny(_: str) -> bool:
    return False


def _repeat_safe(service: str) -> bool:
    """Services where running the identical call twice can't do more than once.
    (toggle, volume_up, increase_speed... are left out: repeating those is meaningful.)"""
    return (service in ("turn_on", "turn_off", "lock", "unlock", "open_cover", "close_cover",
                        "volume_set", "volume_mute", "media_pause", "media_play", "media_stop")
            or service.startswith(("set_", "select_")))


def _expected_state(service: str) -> str | None:
    return {"turn_on": "on", "turn_off": "off"}.get(service)


class HAAgent:
    def __init__(self, ha_url: str | None = None, ha_token: str | None = None,
                 ollama_url: str | None = None, model: str | None = None,
                 history_turns: int = 6, max_tool_calls: int = 8, max_conversations: int = 500):
        self.ha = HAClient(ha_url or os.environ.get("HA_URL", "http://192.168.4.229"),
                           ha_token or os.environ["HA_TOKEN"])
        self.home = Home(self.ha)
        self.catalog: Catalog | None = None
        self.ollama_url = (ollama_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or os.environ.get("HA_AGENT_MODEL", "qwen3.5-4b")
        self.history_turns = history_turns
        self.max_tool_calls = max_tool_calls
        self.max_conversations = max_conversations
        self.settle_seconds = 3.0   # how long to wait for devices to report a new state after an action
        self.settle_poll = 0.3
        self._history: dict[str, list[dict]] = {}   # oldest-used first (see _history_for)
        self._locks: dict[str, asyncio.Lock] = {}
        self._think: dict[str, bool] = {}   # per-conversation thinking toggle (default off = fast)
        self._mode: dict[str, str] = {}     # per-conversation mode (default "general")
        self._http: aiohttp.ClientSession | None = None

    # ---------- lifecycle ----------
    async def start(self) -> None:
        """Load HA's action list and devices. Call once before chat()."""
        self.catalog = Catalog(await self.ha.services())
        await self.home.refresh(force=True)

    async def reload_catalog(self) -> int:
        """Re-read HA's actions (after installing an integration). Returns how many there are."""
        self.catalog = Catalog(await self.ha.services())
        return len(self.catalog.entries)

    async def close(self) -> None:
        await self.ha.close()
        if self._http and not self._http.closed:
            await self._http.close()

    def forget(self, conversation_id: str) -> None:
        self._history.pop(conversation_id, None)

    # ---------- history ----------
    def has_history(self, conversation_id: str) -> bool:
        """Does the agent remember anything for this conversation? False after a restart."""
        return bool(self._history.get(conversation_id))

    def remember(self, conversation_id: str, turns: list[tuple[str, str]]) -> None:
        """Add earlier turns to a conversation, e.g. rebuilt from a Discord thread after a restart.

        turns: (role, text) pairs, oldest first; role is "user" or "assistant". Write user text
        the way chat() stores it: "Name: message" when you pass speaker=, else just the message.
        Blank texts are skipped, assistant text is clipped like chat()'s answers, and only the
        last `history_turns` exchanges are kept. Raises ValueError for any other role.
        """
        msgs = []
        for role, text in turns:
            role = str(role).strip().lower()
            if role not in ("user", "assistant"):
                raise ValueError(f"role must be 'user' or 'assistant', not '{role}'")
            text = str(text or "").strip()
            if text:
                msgs.append({"role": role, "content": self._clip(text) if role == "assistant" else text})
        if not msgs:
            return
        history = self._history_for(conversation_id)
        history += msgs
        self._trim(history)

    @staticmethod
    def _clip(text: str) -> str:
        # Long answers are clipped so code replies don't bloat every later home request.
        return text if len(text) <= CLIP_CHARS else text[:CLIP_CHARS] + " …[clipped]"

    def _trim(self, history: list[dict]) -> None:
        # In place: a chat() running on this conversation holds the same list.
        keep = 2 * max(self.history_turns, 0)
        del history[:len(history) - keep]

    def _history_for(self, cid: str) -> list[dict]:
        """The conversation's history list, marked most recently used. With one Discord thread
        per request, ids pile up forever, so the least recently used ones beyond
        `max_conversations` are dropped (the cog can rebuild them with remember())."""
        history = self._history.pop(cid, None)
        if history is None:
            history = []
        self._history[cid] = history
        while len(self._history) > max(self.max_conversations, 1):
            old = next(iter(self._history))
            del self._history[old]
            lock = self._locks.get(old)
            if lock is not None and not lock.locked():
                del self._locks[old]
        return history

    def thinking(self, conversation_id: str) -> bool:
        """Is thinking switched on for this conversation?"""
        return self._think.get(conversation_id, False)

    def set_thinking(self, conversation_id: str, on: bool | None = None) -> bool:
        """Switch thinking on/off for a conversation; on=None flips it. Returns the new value."""
        new = (not self.thinking(conversation_id)) if on is None else bool(on)
        self._think[conversation_id] = new
        return new

    def mode(self, conversation_id: str) -> str:
        """The conversation's current mode (default "general")."""
        return self._mode.get(conversation_id, DEFAULT_MODE)

    def set_mode(self, conversation_id: str, name: str) -> str:
        """Set the conversation's mode. Raises ValueError for unknown names."""
        name = name.strip().lower()
        if name not in MODES:
            raise ValueError(f"unknown mode '{name}'. Modes: {', '.join(MODES)}")
        self._mode[conversation_id] = name
        return name

    # ---------- the loop ----------
    async def chat(self, conversation_id: str, text: str, confirm: ConfirmFn = _deny,
                   speaker: str | None = None, think: bool | None = None,
                   mode: str | None = None) -> Reply:
        """Answer one message. `confirm(summary)` is awaited before risky actions.

        think: True/False forces thinking for this one message; None uses the conversation's toggle.
        mode:  forces a mode for this one message; None uses the conversation's mode.
        """
        if self.catalog is None:
            await self.start()
        if think is None:
            think = self.thinking(conversation_id)
        mode = (mode or self.mode(conversation_id)).lower()
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}'")
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            return await self._chat(conversation_id, text, confirm, speaker, think, mode)

    async def _chat(self, cid: str, text: str, confirm: ConfirmFn, speaker: str | None,
                    think: bool, mode_name: str) -> Reply:
        t0 = asyncio.get_running_loop().time()
        user = f"{speaker}: {text}" if speaker else text
        # The clock goes at the very end of the newest message, so the system prompt and history
        # stay byte-identical between requests and Ollama can reuse its cached prompt.
        now = datetime.now().strftime("%a %Y-%m-%d %H%M")
        user_now = f"{user}\n[now: {now}]"
        history = self._history_for(cid)
        reply = Reply(text="", thought=think)

        if mode_name == "general":
            try:
                await self.home.refresh()
            except HAError as e:   # routing can use the last known device names; don't fail "what's 2+2"
                log.warning("device refresh for routing failed: %s", e)
            picked = route(text, self.home.device_words())
            if picked:
                mode_name, reply.routed_by = picked, "keywords"

        thoughts: list[str] = []
        mode = MODES[mode_name]
        messages = self._start(mode, history, user_now)
        while True:
            msg = await self._ollama(messages, think, mode)
            if msg.get("thinking"):
                thoughts.append(msg["thinking"].strip())
                reply.thinking = "\n\n".join(thoughts)
            calls = msg.get("tool_calls") or []

            # General mode handing off: restart the turn in the specialist mode (once).
            switch = next((c for c in calls if c.get("function", {}).get("name") == "switch_mode"), None)
            if switch and mode.name == "general":
                args = self._args(switch["function"].get("arguments"))
                target = str(args.get("mode", "")).lower() if isinstance(args, dict) else ""
                if target in MODES and target != "general":
                    mode, reply.routed_by = MODES[target], "model"
                    messages = self._start(mode, history, user_now)
                    continue

            if calls and reply.tool_calls >= self.max_tool_calls:
                # Out of tool calls but the model still wants more: ask once more with no tools,
                # so the answer reflects what actually happened instead of a blind "Done.".
                messages.append({"role": "user", "content": "[Tool limit reached. Answer now from "
                                 "the results above and say what was not done.]"})
                msg = await self._ollama(messages, think, replace(mode, tools=[]))
                calls = []
            if not calls:
                reply.text = (msg.get("content") or "").strip() or "Done."
                break
            messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                reply.tool_calls += 1
                result = await self._run_tool(fn.get("name", ""), fn.get("arguments") or {}, confirm, reply)
                messages.append({"role": "tool", "tool_name": fn.get("name", ""), "content": result})

        reply.mode = mode.name
        # Only the visible conversation is remembered (shared across modes, so "turn it back on"
        # still makes sense after a switch).
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": self._clip(reply.text)}]
        self._trim(history)
        reply.seconds = asyncio.get_running_loop().time() - t0
        return reply

    @staticmethod
    def _start(mode: Mode, history: list[dict], user_now: str) -> list[dict]:
        return [{"role": "system", "content": mode.system}, *history, {"role": "user", "content": user_now}]

    def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))
        return self._http

    async def _ollama(self, messages: list[dict], think: bool, mode: Mode) -> dict:
        self._session()
        # think, tools and temperature are per-request: changing them never reloads the model.
        body = {"model": self.model, "messages": messages, "stream": False,
                "think": think, "keep_alive": "30m", "options": {"temperature": mode.temperature}}
        if mode.tools:
            body["tools"] = mode.tools
        async with self._http.post(f"{self.ollama_url}/api/chat", json=body) as r:
            raw = await r.text()
        # Errors aren't always JSON (a crashed runner answers in plain text), so parse carefully.
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if r.status >= 400 or not isinstance(data, dict) or "message" not in data:
            detail = data.get("error", raw) if isinstance(data, dict) else raw
            raise RuntimeError(f"Ollama error {r.status}: {str(detail)[:300]}")
        return data["message"]

    # ---------- tools ----------
    @staticmethod
    def _args(args) -> dict | None:
        """Tool arguments as a dict; None when the model sent something that isn't a JSON object."""
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                return None
        if args is None:
            return {}
        return args if isinstance(args, dict) else None

    async def _run_tool(self, name: str, args: dict, confirm: ConfirmFn, reply: Reply) -> str:
        args = self._args(args)
        if args is None:
            return "error: arguments must be a JSON object"
        try:
            if name == "status":
                return await self._status(str(args.get("target", "")))
            if name == "find":
                return self._find(str(args.get("what", "")))
            if name == "use":
                return await self._use(str(args.get("action", "")), args.get("target"),
                                       args.get("options") or {}, confirm, reply)
            if name == "web_search":
                return await web.web_search(str(args.get("query", "")))
            if name == "open_url":
                return await web.open_url(str(args.get("url", "")), self._session())
            if name == "calc":
                return web.calc(str(args.get("expression", "")))
            return f"error: no tool '{name}'."
        except HAError as e:
            return f"error: {e}"

    async def _status(self, target: str) -> str:
        await self.home.refresh()
        ids, problem = self.home.resolve(target)
        if problem:
            return f"error: {problem}"
        hit = self.home.area(target)
        lines = [self.home.line(e) for e in ids[:25]]
        head = f"{hit[0]} ({len(ids)} devices):\n" if hit else ""
        return head + "\n".join(lines)

    def _find(self, what: str) -> str:
        hits = self.catalog.find(what)
        if not hits:
            return f"nothing matched '{what}'. Try other words, e.g. the device type ('light', 'fan')."
        return "\n".join(e.line() for e in hits)

    async def _use(self, action: str, target, options: dict, confirm: ConfirmFn, reply: Reply) -> str:
        entry = self.catalog.get(action)
        if not entry:
            close = self.catalog.closest_names(action)
            hint = f" Did you mean: {', '.join(close)}?" if close else " Call find first."
            return f"error: no action '{action}'.{hint}"
        options = self._args(options)
        if options is None:
            return "error: options must be an object like {\"percentage\": 50}"
        action = entry.name   # normalized: "Lock.Unlock " must still hit CONFIRM_ACTIONS

        unknown = [k for k in options if k not in entry.options]
        if unknown:
            valid = ", ".join(entry.options) or "none"
            return f"error: {action} has no option {', '.join(unknown)}. Valid options: {valid}"
        missing = [k for k, o in entry.options.items() if o.required and k not in options]
        if missing:
            return f"error: {action} needs: " + "; ".join(
                f"{k} {entry.options[k].hint}".strip() for k in missing)

        data = dict(options)
        targets: list[str] = []
        if target:
            await self.home.refresh()
            # fan.set_percentage should only hit fans; homeassistant.* may hit anything.
            domains = None if entry.domain in ("homeassistant", "script", "scene") else {entry.domain}
            targets, problem = self.home.resolve(str(target), domains)
            if problem and domains:
                targets, problem = self.home.resolve(str(target))
            if problem:
                return f"error: {problem}"
            # Adjusting a whole area ("dim the bedroom") shouldn't switch on lights that are off.
            if options and len(targets) > 1:
                lit = [t for t in targets if self.home.state_of(t) not in ("off", "unavailable")]
                if lit:
                    targets = lit
            data["entity_id"] = targets
        elif entry.has_target:
            return f"error: {action} needs a target (a device or area)."

        names = [self.home.name_of(t) for t in targets]
        if _repeat_safe(entry.service) and any(
                a.ok and a.action.split(".", 1)[-1] == entry.service and a.targets == names
                and a.options == options for a in reply.actions):
            return ("already done earlier in this message; Home Assistant accepted it. "
                    "Do not run it again. Devices can take a few seconds to report the new state.")
        risky = (action in CONFIRM_ACTIONS or entry.domain in CONFIRM_DOMAINS
                 or (action in GENERIC_OPENERS
                     and any(t.split(".", 1)[0] in SECURITY_DOMAINS for t in targets)))
        if risky:
            summary = f"{action} on {', '.join(names) or 'Home Assistant'}" + (f" with {options}" if options else "")
            try:
                allowed = await confirm(summary) is True
            except Exception:   # a broken confirm UI must never mean "yes"
                log.exception("confirm() raised; treating it as declined")
                allowed = False
            if not allowed:
                reply.actions.append(ActionRecord(action, names, options, False, "declined"))
                return "The user declined this action. Do not retry it; say it was not done."

        before = self.home.snapshot(targets)
        try:
            resp = await self.ha.call(entry.domain, entry.service, data,
                                      want_response=entry.response != "none")
        except HAError as e:
            reply.actions.append(ActionRecord(action, names, options, False, str(e)))
            return f"error: {e}"

        reply.actions.append(ActionRecord(action, names, options, True, "ok"))
        if isinstance(resp, dict) and "service_response" in resp:
            return "done. response: " + json.dumps(resp["service_response"])[:1500]
        try:
            # HA answers as soon as it has sent the command; many lights and plugs report their
            # new state a moment later. Showing the old "on" right away made the model think the
            # call failed and send it again (4x for one "turn off my lights").
            settled = await self._settle(targets, before, _expected_state(entry.service))
        except HAError as e:
            # The action already ran. Reporting an error here would make the model retry it.
            log.warning("refresh after %s failed: %s", action, e)
            return "done. (couldn't read the new state)"
        if not targets:
            return "done."
        if not settled:
            return ("done. Home Assistant accepted it, but the device hasn't reported its new state "
                    "yet (that can take a few seconds). Do not run it again; tell the user it was sent.")
        after = "\n".join(self.home.line(t) for t in targets[:10])
        return f"done. now:\n{after}"

    async def _settle(self, targets: list[str], before: dict, expected: str | None) -> bool:
        """Re-read states until a target changed, for up to `settle_seconds`.

        Returns True when the shown state can be trusted: something changed, or nothing was
        expected to change (e.g. turning off what was already off).
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settle_seconds
        while True:
            await self.home.refresh(force=True)
            if not targets or self.home.snapshot(targets) != before:
                return True
            if expected and all(self.home.state_of(t) == expected for t in targets):
                return True     # already in the asked-for state before the call
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(self.settle_poll)
