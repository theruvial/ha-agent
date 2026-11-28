"""The agent: modes (general / code) on LangChain's create_agent, with a local Qwen.

Each turn starts with focused tool searches. A tool is callable after discovery.

The model server is Strata (OpenAI-compatible, the default) or Ollama: a URL ending in /v1 is
spoken to as OpenAI, anything else as Ollama.

LangChain runs the tool loop and validates tool arguments. Home Assistant handling includes
device lookup, confirmation, duplicate action checks, and waiting for new device state.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Literal

import aiohttp
import httpx
import ollama
import openai
from langchain.agents import create_agent
from langchain.agents.middleware import (AgentMiddleware, ModelCallLimitMiddleware,
                                         ToolCallLimitMiddleware)
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from . import everyday, fast, learn, memory, timers, web
from .attachments import MAX_ATTACHMENTS, Attachment, attachment_context
from .catalog import Catalog, words
from .files import FileWorkspace
from .ha import HAClient, HAError
from .home import Home
from .modes import (DEFAULT_MODE, MODES, SEARCH_TOOLS, Mode, asked_about_devices,
                    asked_about_timers, claims_device_action, claims_timer_action, route)
from .tools import SPECS, model_schema, search_matches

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
CONTEXT_CHARS = 48_000   # history character budget (~4 chars/token ≈ 12k tokens); see _trim_chars

ConfirmFn = Callable[[str], Awaitable[bool]]
StepFn = Callable[[dict], None]   # chat(on_step=): gets one plain dict per step (see _Steps)
STEP_RESULT_CHARS = 4000          # safety cap on a tool result sent to on_step
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FolderGrantRequest:
    path: str
    access: Literal["read", "read_write"]
    user_id: str
    conversation_id: str
    approver_ids: tuple[str, ...]


@dataclass(frozen=True)
class FolderGrantDecision:
    action: Literal["yes", "no", "ask"]
    approver_id: str | None = None
    text: str = ""


@dataclass(frozen=True)
class AskUserRequest:
    question: str
    user_id: str
    conversation_id: str


FolderApprovalFn = Callable[[FolderGrantRequest], Awaitable[FolderGrantDecision]]
AskUserFn = Callable[[AskUserRequest], Awaitable[bool | None]]


@dataclass
class ActionRecord:
    action: str
    targets: list[str]
    options: dict
    ok: bool
    result: str
    entity_ids: list[str] = field(default_factory=list)   # the targets as entity ids (targets holds names)


@dataclass
class ReplyFile:
    filename: str
    data: bytes = field(repr=False)


@dataclass
class Reply:
    text: str
    actions: list[ActionRecord] = field(default_factory=list)
    tool_calls: int = 0
    seconds: float = 0.0
    thought: bool = False          # whether thinking was on for this reply
    thinking: str = ""             # the model's reasoning, if it thought (not part of `text`)
    mode: str = ""                 # mode that produced the answer: "general" | "code"
    # How the answer was reached: "keywords" | "model" (general handed it to code), "fast" (a fast
    # path rule, no model) | "learned" (a phrasing learned from the model, no model) | "".
    routed_by: str = ""
    files: list[ReplyFile] = field(default_factory=list)
    attachment_errors: list[str] = field(default_factory=list)
    duplicate: bool = False
    stopped: bool = False


async def _deny(_: str) -> bool:
    return False


@dataclass
class Turn:
    """Per-message context the tools see (LangChain ToolRuntime.context)."""
    confirm: ConfirmFn
    reply: Reply
    switch_to: str | None = None   # set by switch_mode
    speaker: str | None = None     # who sent the message (saved with notes)
    conversation_id: str = ""      # where a timer's alert goes
    timer_calls: int = 0           # timer tools run this message (see claims_timer_action)
    device_calls: int = 0          # status/use run this message (see claims_device_action)
    on_step: StepFn | None = None  # chat(on_step=); travels per message, never in the cached agents
    user_id: str | None = None
    is_dm: bool = False
    mode_name: str = "general"
    attachments: tuple[Attachment, ...] = ()
    discovered: set[str] = field(default_factory=set)
    home_actions: set[str] = field(default_factory=set)
    offered: set[str] = field(default_factory=set)
    offered_actions: set[str] = field(default_factory=set)
    memory_management: bool = False
    approve_folder: FolderApprovalFn | None = None
    ask_user: AskUserFn | None = None
    folder_text: list[str] = field(default_factory=list)
    interaction_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def note_scope(self) -> str | None:
        if self.is_dm and self.user_id:
            return f"discord-user:{self.user_id}"
        if self.conversation_id.startswith("discord:") or self.user_id is not None:
            return f"conversation:{self.conversation_id}"
        return None

    def emit(self, kind: str, **data) -> None:
        """Send one step to on_step. A failing callback is logged and never breaks the answer."""
        if self.on_step is None:
            return
        try:
            self.on_step({"type": kind, **data})
        except Exception:
            log.exception("on_step failed")


@dataclass
class _ActiveTurn:
    task: asyncio.Task[Reply]
    user_id: str | None
    stopping: bool = False
    finished: asyncio.Event = field(default_factory=asyncio.Event)


async def _ready(value: str) -> str:
    return value


def _to_lc(m: dict) -> BaseMessage:
    return HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])


def _text(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, list):   # content blocks
        c = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c or "").strip()


def _repeat_safe(service: str) -> bool:
    """Services where running the identical call twice can't do more than once.
    (toggle, volume_up, increase_speed... are left out: repeating those is meaningful.)"""
    return (service in ("turn_on", "turn_off", "lock", "unlock", "open_cover", "close_cover",
                        "volume_set", "volume_mute", "media_pause", "media_play", "media_stop")
            or service.startswith(("set_", "select_")))


def _expected_state(service: str) -> str | None:
    return {"turn_on": "on", "turn_off": "off"}.get(service)


def _flag(value: bool | None, env: str) -> bool:
    if value is not None:
        return bool(value)
    return os.environ.get(env, "1").strip().lower() not in ("0", "false", "off", "no")


def _names(names: list[str]) -> str:
    if len(names) > 4:
        names = names[:3] + [f"{len(names) - 3} more"]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


DEFAULT_LLM_URL = "http://127.0.0.1:8080/v1"     # Strata
DEFAULT_MODEL = "qwen3.8-flash-next-coder-iq1_m"   # what Strata reports; it serves whatever it loaded


class LLMError(RuntimeError):
    """The model server is down or answered with an error. Message starts with "Model server"
    (Strata / OpenAI-compatible) or "Ollama"."""


class _ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps the server's thinking text.

    Stock langchain-openai drops non-standard response fields; Strata (like llama.cpp and vLLM)
    returns the thinking as `reasoning_content` beside the answer. It goes into
    additional_kwargs["reasoning_content"], where ChatOllama puts it too.
    """
    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for gen, choice in zip(result.generations, data.get("choices") or []):
            msg = choice.get("message") or {}
            text = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(text, str) and text.strip():
                gen.message.additional_kwargs["reasoning_content"] = text
        return result


class _Tool(StructuredTool):
    """A StructuredTool that shows the model the trimmed schema (tools.model_schema) and still
    validates calls against the full pydantic model."""

    @property
    def tool_call_schema(self) -> dict:
        return model_schema(self.args_schema)


class _ToolDiscovery(AgentMiddleware):
    """Expose and enforce the tools offered for the model step that emitted a call."""

    def __init__(self, agent: HAAgent, mode: Mode):
        super().__init__()
        self.agent, self.mode = agent, mode

    async def awrap_model_call(self, request, handler):
        turn = request.runtime.context
        turn.offered = set(self.agent._visible(self.mode, turn))
        turn.offered_actions = set(turn.home_actions)
        return await handler(request.override(
            tools=[t for t in request.tools if getattr(t, "name", None) in turn.offered]))

    async def awrap_tool_call(self, request, handler):
        call, turn = request.tool_call, request.runtime.context
        name = call["name"]
        if name not in turn.offered:
            return ToolMessage(f"error: {name} is unavailable. Discover it with a search tool first.",
                               tool_call_id=call["id"], name=name, status="error")
        action = call["args"].get("action") if name == "use" else None
        if isinstance(action, str) and action.strip().lower() not in turn.offered_actions:
            return ToolMessage("error: discover this exact Home Assistant action with search_home first.",
                               tool_call_id=call["id"], name=name, status="error")
        return await handler(request)


class _Steps(AgentMiddleware):
    """Reports each model call and each finished tool call to the message's on_step, as it happens.

    Outermost middleware, so it sees what the model really returned and what the model is told
    back. It changes nothing: requests and responses pass through untouched. A call that
    configured tool-call limit refuses never reaches the tool wrapper, so it gets no `tool` event
    (it shows up only in the `model` event's calls).
    """

    async def awrap_model_call(self, request, handler):
        response = await handler(request)
        turn = request.runtime.context
        if turn.on_step is not None:
            msgs = getattr(response, "result", None) or [response]
            msg = next((m for m in msgs if isinstance(m, AIMessage)), None)
            if msg is not None:
                turn.emit("model", thinking=str(msg.additional_kwargs.get("reasoning_content") or ""),
                          calls=[{"id": c.get("id"), "name": c.get("name"), "args": c.get("args")}
                                 for c in msg.tool_calls])
        return response

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        turn = request.runtime.context
        if turn.on_step is not None:
            if isinstance(result, ToolMessage):
                content = _text(result)
                # A tool's own "error: ..." comes back with status success: the text is the only sign.
                ok = (getattr(result, "status", "success") != "error"
                      and not content.startswith(("error", "The user declined")))
            else:   # a Command (state update), no text for the model
                content, ok = "", True
            turn.emit("tool", id=request.tool_call.get("id"), name=request.tool_call.get("name"),
                      ok=ok, result=content[:STEP_RESULT_CHARS])
        return result


class HAAgent:
    def __init__(self, ha_url: str | None = None, ha_token: str | None = None,
                 ollama_url: str | None = None, model: str | None = None,
                 history_turns: int = 6, max_tool_calls: int | None = None, max_conversations: int = 500,
                 context_chars: int = CONTEXT_CHARS,
                 llm_url: str | None = None, embed_url: str | None = None,
                 embed_model: str | None = None, data_dir: str | os.PathLike | None = None,
                 docs_dir: str | os.PathLike | None = None,
                 on_timer: timers.TimerCallback | None = None,
                 fast_path: bool | None = None, learn_phrases: bool | None = None,
                 folder_grants: str | os.PathLike | None = None,
                 folder_approver_ids: Sequence[str] | None = None):
        self.ha = HAClient(ha_url or os.environ.get("HA_URL", "http://192.168.4.229"),
                           ha_token or os.environ["HA_TOKEN"])
        self.home = Home(self.ha)
        self.catalog: Catalog | None = None
        # llm_url is the model server; ollama_url is its old name and still works.
        self.llm_url = (llm_url or ollama_url or os.environ.get("HA_AGENT_LLM_URL")
                        or os.environ.get("OLLAMA_URL") or DEFAULT_LLM_URL).rstrip("/")
        self.ollama_url = self.llm_url
        self.openai_api = self.llm_url.endswith("/v1")
        self.model = model or os.environ.get("HA_AGENT_MODEL", DEFAULT_MODEL)
        self.history_turns = history_turns
        self.context_chars = context_chars
        self.max_tool_calls = max_tool_calls
        self.max_conversations = max_conversations
        self.settle_seconds = 3.0   # how long to wait for devices to report a new state after an action
        self.settle_poll = 0.3
        self._history: dict[str, list[dict]] = {}   # oldest-used first (see _history_for)
        self._locks: dict[str, asyncio.Lock] = {}
        self._active_turns: dict[str, _ActiveTurn] = {}
        self._think: dict[str, bool] = {}   # per-conversation thinking toggle (default off = fast)
        self._mode: dict[str, str] = {}     # per-conversation mode (default "general")
        self._http: aiohttp.ClientSession | None = None
        # Long-term notes and the documents folder: nomic-embed-text in Ollama, on the CPU.
        self.embedder = memory.Embedder(
            embed_url or os.environ.get("HA_AGENT_EMBED_URL", memory.DEFAULT_EMBED_URL),
            embed_model or os.environ.get("HA_AGENT_EMBED_MODEL", memory.DEFAULT_EMBED_MODEL),
            self._session)
        self.data_dir = Path(data_dir or os.environ.get("HA_AGENT_DATA_DIR")
                             or Path.home() / ".golurk-agent")
        self.notes = memory.Notes(self.data_dir / "notes.json", self.embedder)
        self.conversations = memory.ConversationMemory(self.data_dir / "conversations.sqlite3", self.embedder)
        grants = folder_grants or os.environ.get("HA_AGENT_FOLDER_GRANTS")
        self.files = FileWorkspace(self.data_dir / "workspaces", Path(grants) if grants else None)
        ids = (os.environ.get("HA_AGENT_FOLDER_APPROVER_IDS", "").split(",")
               if folder_approver_ids is None else folder_approver_ids)
        self.folder_approver_ids = tuple(dict.fromkeys(value.strip() for value in ids if value.strip()))
        if any(not value.isascii() or not value.isdecimal() for value in self.folder_approver_ids):
            raise ValueError("folder approvers must be Discord user IDs")
        docs = docs_dir or os.environ.get("HA_AGENT_DOCS_DIR")
        self.docs = (memory.Docs(Path(docs).expanduser(), self.data_dir / "docs_index.json",
                                 self.embedder, excluded=self.files.is_private) if docs else None)
        # on_timer(conversation_id, text) is how a finished timer reaches the chat; the host sets it.
        self.on_timer = on_timer
        self.timers = timers.Timers(self.data_dir / "timers.json", lambda: self.on_timer)
        # Fast path: plain commands answered without the model (fast.py), plus phrasings learned
        # from the model (learn.py). Both on unless turned off here or with HA_AGENT_FAST_PATH=0 /
        # HA_AGENT_LEARN=0.
        self.fast_path = _flag(fast_path, "HA_AGENT_FAST_PATH")
        self.learn_phrases = _flag(learn_phrases, "HA_AGENT_LEARN")
        self._learned = learn.Learned(self.data_dir / "learned.json")
        self._last_target: dict[str, list[str]] = {}   # entity ids each conversation last acted on
        self._last_pattern: dict[str, tuple[str, float]] = {}   # learned pattern behind the last reply
        self._tools = self._build_tools()
        self._agents: dict[tuple[str, bool], object] = {}   # (mode, think) -> compiled agent

    # ---------- lifecycle ----------
    async def start(self) -> None:
        """Load HA's action list and devices. Call once before chat()."""
        self.catalog = Catalog(await self.ha.services())
        await self.home.refresh(force=True)
        self.timers.start()   # re-arm timers saved before a restart

    async def reload_catalog(self) -> int:
        """Re-read HA's actions (after installing an integration). Returns how many there are."""
        self.catalog = Catalog(await self.ha.services())
        return len(self.catalog.entries)

    async def close(self) -> None:
        self.timers.stop()
        await self.ha.close()
        if self._http and not self._http.closed:
            await self._http.close()

    async def index_documents(self) -> str:
        """Re-index the documents folder now (search_docs also does it, at most once a minute)."""
        if self.docs is None:
            return "no documents folder is set (docs_dir or HA_AGENT_DOCS_DIR)"
        return await self.docs.refresh(force=True)

    def forget(self, conversation_id: str) -> None:
        self.conversations.forget(conversation_id)
        self._history.pop(conversation_id, None)
        self._last_target.pop(conversation_id, None)
        self._last_pattern.pop(conversation_id, None)

    # ---------- learned phrasings ----------
    def learned(self) -> list[dict]:
        """Phrasings learned from the model: {pattern, action, count, promoted, seen}, promoted
        first. Promoted ones skip the model; the rest are still being counted."""
        return self._learned.list()

    def unlearn(self, pattern: str) -> bool:
        """Forget one learned phrasing (as learned() shows it). False if there was none."""
        return self._learned.remove(pattern)

    # ---------- history ----------
    def has_history(self, conversation_id: str) -> bool:
        """Does this conversation have recent context, in memory or on disk?"""
        return bool(self._history.get(conversation_id)
                    or self.conversations.recent(conversation_id, min(self.history_turns, 1)))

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
        # Turn count first, then character budget: one long tool-heavy turn can crowd out
        # several short ones, so `history_turns` alone doesn't bound context size.
        keep = 2 * max(self.history_turns, 0)
        del history[:max(0, len(history) - keep)]
        self._trim_chars(history)

    def _trim_chars(self, history: list[dict]) -> None:
        """Drop oldest turns until the history fits CONTEXT_CHARS (~4 chars/token), so a
        conversation stays inside the model's context window even when a single turn is huge."""
        budget = max(self.context_chars, 0)

        def size(msgs: list[dict]) -> int:
            return sum(len(str(m.get("content", ""))) for m in msgs)

        while len(history) > 2 and size(history) > budget:
            del history[0]
            if history and history[0]["role"] == "assistant":
                del history[0]   # keep exchanges paired so the model sees a clean user turn first

    def _history_for(self, cid: str) -> list[dict]:
        """The conversation's history list, marked most recently used. With one Discord thread
        per request, ids pile up forever, so the least recently used ones beyond
        `max_conversations` are dropped from RAM and can be restored from disk."""
        history = self._history.pop(cid, None)
        if history is None:
            try:
                history = self.conversations.recent(cid, self.history_turns)
            except (OSError, sqlite3.Error):
                log.warning("could not restore recent conversation context", exc_info=True)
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
        name = MODES.resolve(name)   # "home" is general now
        if name not in MODES:
            raise ValueError(f"unknown mode '{name}'. Modes: {', '.join(MODES)}")
        self._mode[conversation_id] = name
        return name

    # ---------- the loop (LangChain create_agent) ----------
    async def stop(self, conversation_id: str, *, user_id: str | None = None) -> bool:
        """Cancel this requester's active turn and wait for its chat lock to be released."""
        active = self._active_turns.get(conversation_id)
        if active is None or active.user_id != user_id or active.stopping or active.task.done():
            return False
        active.stopping = True
        active.task.cancel()
        await active.finished.wait()
        return True

    async def chat(self, conversation_id: str, text: str, confirm: ConfirmFn = _deny,
                   speaker: str | None = None, think: bool | None = None,
                   mode: str | None = None, on_step: StepFn | None = None, *,
                   user_id: str | None = None, message_id: str | None = None,
                   is_dm: bool = False, attachments: Sequence[Attachment] = (),
                   approve_folder: FolderApprovalFn | None = None, ask_user: AskUserFn | None = None) -> Reply:
        """Answer one message. `confirm(summary)` is awaited before risky actions.

        think: True/False forces thinking for this one message; None uses the conversation's toggle.
        mode:  forces a mode for this one message; None uses the conversation's mode.
        on_step: called (not awaited) with a dict per step while the model works, all before
                 this returns or raises: {"type": "model", "thinking", "calls": [{"id", "name",
                 "args"}]}, {"type": "tool", "id", "name", "ok", "result"} and {"type": "note",
                 "text"}. It must return at once; if it raises, the error is logged and ignored.
                 Fast-path and learned answers use no model and send nothing.
        user_id, message_id, is_dm: verified host metadata for memory, deduplication and file grants.
        attachments: uploads already read by the host, available only for this turn.
        approve_folder, ask_user: optional host interactions for folder approval and yes/no questions.
        A turn cancelled by stop() returns a reply with stopped=True.
        """
        if self.catalog is None:
            await self.start()
        if think is None:
            think = self.thinking(conversation_id)
        mode = MODES.resolve(mode or self.mode(conversation_id))
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}'")
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            if message_id and not self.conversations.claim(conversation_id, message_id):
                return Reply(text="", mode=mode, duplicate=True)
            reply = Reply(text="", thought=think)
            turn = Turn(confirm=confirm, reply=reply, speaker=speaker, conversation_id=conversation_id,
                        on_step=on_step, user_id=user_id, is_dm=is_dm, mode_name=mode,
                        attachments=tuple(attachments[:MAX_ATTACHMENTS]), approve_folder=approve_folder,
                        ask_user=ask_user, folder_text=[text])
            upload_context = ""
            if attachments:
                upload_context, reply.attachment_errors = attachment_context(attachments)
            started = asyncio.get_running_loop().time()
            worker = asyncio.create_task(self._chat(conversation_id, text, think, mode, turn, upload_context))
            active = _ActiveTurn(worker, user_id)
            self._active_turns[conversation_id] = active
            try:
                reply = await worker
            except asyncio.CancelledError:
                if not active.stopping or asyncio.current_task().cancelling():
                    raise
                reply.stopped = True
                reply.mode = turn.mode_name
                reply.seconds = asyncio.get_running_loop().time() - started
                return reply
            finally:
                self._active_turns.pop(conversation_id)
                active.finished.set()
            history_user = f"{speaker}: {text}" if speaker else text
            archive = not attachments and not turn.memory_management and bool(text.strip())
            try:
                self.conversations.record(conversation_id, message_id,
                                          history_user[:1600] if archive else None,
                                          self._clip(reply.text) if archive else None)
            except (OSError, sqlite3.Error):
                log.warning("could not persist conversation context", exc_info=True)
            return reply

    async def _chat(self, cid: str, text: str, think: bool, mode_name: str,
                    turn: Turn, upload_context: str) -> Reply:
        t0 = asyncio.get_running_loop().time()
        user = f"{turn.speaker}: {text}" if turn.speaker else text
        # The clock goes at the very end of the newest message, so the system prompt and history
        # stay byte-identical between requests and Ollama can reuse its cached prompt.
        now = datetime.now().strftime("%a %Y-%m-%d %H%M")
        history = self._history_for(cid)
        reply = turn.reply

        if mode_name == "general":
            try:
                await self.home.refresh()
            except HAError as e:   # routing can use the last known device names; don't fail "what's 2+2"
                log.warning("device refresh for routing failed: %s", e)
            # Only code is a handoff now; the house is general's own.
            if route(text, self.home.device_words()) == "code":
                mode_name, reply.routed_by = "code", "keywords"

        # "no, I meant..." right after a learned phrasing ran (or was counted): forget that phrasing.
        prev = self._last_pattern.pop(cid, None)
        if prev and time.time() - prev[1] < 300 and learn.CORRECTION.match(fast.normalize(text)):
            self._learned.reject(prev[0])

        if mode_name == "general" and not upload_context and self.fast_path and self.catalog is not None:
            done = await self._fast(cid, text, user, turn, t0)
            if done is not None:
                return done

        recall = await self._recall(turn, text)
        folders = self.files.folder_context(cid, turn.user_id, turn.is_dm)
        folder_context = "Authorized folders (JSON):\n" + json.dumps(folders, ensure_ascii=False) if folders else ""
        context = "\n\n".join(part for part in (recall, folder_context, upload_context) if part)
        prompt = f"User request:\n{user}\n\n{context}" if context else user
        start = [_to_lc(m) for m in history] + [HumanMessage(f"{prompt}\n[now: {now}]")]
        messages = start
        device_checked = nudged = timer_checked = False
        for _ in range(6):   # a handoff, a broken-call retry, a text-call nudge, a timer and a device check; never a loop
            turn.mode_name = mode_name
            result = await self._invoke(self._agent(mode_name, think), messages, turn)
            last = result["messages"][-1]
            if isinstance(last, ToolMessage) and last.name == "switch_mode":
                if turn.switch_to:      # handoff: answer the same message in the specialist mode
                    mode_name, reply.routed_by, turn.switch_to = turn.switch_to, "model", None
                    messages = start
                    turn.emit("note", text=f"Switched to {mode_name} mode.")
                else:                   # invalid mode: let general see the error and carry on
                    messages = result["messages"]
                    turn.emit("note", text="It asked for a mode that doesn't exist, so it carried on here.")
            elif isinstance(last, AIMessage) and last.invalid_tool_calls and not _text(last):
                # Only unparseable tool calls: LangChain stops there with no answer. Say so once.
                names = ", ".join(c.get("name") or "?" for c in last.invalid_tool_calls)
                messages = result["messages"] + [HumanMessage(
                    f"[Your call to {names} had arguments that weren't a JSON object. "
                    "Fix the call, or answer without it.]")]
                turn.emit("note", text="A tool call had unreadable arguments, so it was asked to fix it.")
            elif (isinstance(last, AIMessage) and not last.tool_calls and not nudged
                  and "<tool_call>" in _text(last)):
                # A call written as text, usually to a tool that doesn't exist (an HA action name
                # like homeassistant.turn_off instead of use). The server can't parse it, so it
                # arrives as the "answer". Point at the real tools once.
                nudged = True
                names = ", ".join(self._visible(MODES[mode_name], turn)) or "none"
                messages = result["messages"] + [HumanMessage(
                    f"[That tool call was written as text, so nothing ran. Your tools are: {names}. "
                    "Call one of them, or answer without tools.]")]
                turn.emit("note", text="A tool call was written as text, so nothing ran; asked again.")
            elif (mode_name == "general" and not timer_checked and not turn.timer_calls
                  and asked_about_timers(text) and claims_timer_action(_text(last))):
                # "Pasta timer cancelled" with no timer tool run: nothing changed. Send it back once.
                timer_checked = True
                messages = result["messages"] + [HumanMessage(
                    "[You said a timer was set, cancelled or running, but no timer tool ran, so "
                    "nothing changed. Discover the timer tool with search_assistant and use it, or tell the "
                    "user it wasn't done.]")]
                turn.emit("note", text="It claimed a timer change without using a timer tool; sent back.")
            elif (mode_name == "general" and not device_checked and not turn.device_calls
                  and asked_about_devices(text, self.home.device_words())
                  and claims_device_action(_text(last))):
                # "I've turned them on" with no device tool run: nothing changed. Send it back once.
                log.info("claimed a device action without a device tool; sending it back")
                device_checked = True
                messages = result["messages"] + [HumanMessage(
                    "[You said a device changed, but no device tool ran. Use search_home to discover "
                    "the action and call it, or tell the user it wasn't done.]")]
                turn.emit("note", text="It claimed a device change without using a device tool; sent back.")
            else:
                break

        new = result["messages"][len(messages):]
        reply.thinking = "\n\n".join(
            m.additional_kwargs["reasoning_content"].strip() for m in new
            if isinstance(m, AIMessage) and m.additional_kwargs.get("reasoning_content"))
        reply.text = _text(result["messages"][-1]) or "Done."
        reply.mode = mode_name
        # One plain, safe action: count the phrasing toward learning it (learn.py).
        if (self.learn_phrases and not upload_context and mode_name == "general" and not reply.routed_by
                and len(reply.actions) == 1 and reply.actions[0].ok and not turn.timer_calls):
            self._observe(cid, text, reply.actions[0])
        acted = [a for a in reply.actions if a.ok and a.entity_ids]
        if acted:
            self._last_target[cid] = acted[-1].entity_ids
        # Only the visible conversation is remembered (shared across modes, so "turn it back on"
        # still makes sense after a switch).
        if not upload_context and not turn.memory_management:
            history += [{"role": "user", "content": user}, {"role": "assistant", "content": self._clip(reply.text)}]
            self._trim(history)
        reply.seconds = asyncio.get_running_loop().time() - t0
        return reply

    # ---------- fast path ----------
    async def _fast(self, cid: str, text: str, user: str, turn: Turn, t0: float) -> Reply | None:
        """Answer without the model when fast.match() has a plan and it runs cleanly. None sends
        the message to the model, with nothing changed."""
        plan = fast.match(text, self.home, self.catalog, self._last_target.get(cid),
                          self._learned if self.learn_phrases else None)
        if plan is None:
            return None
        reply = Reply(text="")
        try:
            out = await self._run_plan(plan, cid, turn, reply)
        except HAError as e:
            log.warning("fast path %s failed, asking the model: %s", plan.kind, e)
            return None
        if out is None:
            log.info("fast path passed on a %s plan; asking the model", plan.kind)
            return None
        reply.text, reply.mode, reply.routed_by, reply.tool_calls = out, "general", plan.source, 1
        history = self._history_for(cid)
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply.text}]
        self._trim(history)
        if plan.targets and plan.kind in ("use", "status"):
            self._last_target[cid] = plan.targets
        if plan.pattern:
            self._last_pattern[cid] = (plan.pattern, time.time())
        reply.seconds = asyncio.get_running_loop().time() - t0
        return reply

    async def _run_plan(self, plan: fast.Plan, cid: str, turn: Turn, reply: Reply) -> str | None:
        """Carry out a fast-path plan; the answer text, or None when the model should take over."""
        if plan.kind == "use":
            result = await self._use(plan.action, None, plan.options, turn.confirm, reply,
                                     entity_ids=plan.targets or None)
            if result.startswith(("error", "The user declined")) or not reply.actions or not reply.actions[-1].ok:
                return None
            return self._done_text(plan, reply.actions[-1], result)
        if plan.kind == "status":
            return fast.answer_status(self.home, plan)
        if plan.kind == "measure":
            line = self.home.line(plan.targets[0])
            return f"{self.home.name_of(plan.targets[0])} is {line.split(']: ', 1)[-1]}."
        if plan.kind == "timer_set":
            r = self.timers.add(cid, plan.duration, plan.label, turn.speaker)
            return None if r.startswith("error") else f"{r[0].upper()}{r[1:]}. I'll ping you here when it's done."
        if plan.kind == "timer_list":
            r = self.timers.list(cid, plan.label)
            return "No timers are running." if r == "no timers running" else r[0].upper() + r[1:]
        if plan.kind == "timer_cancel":
            which = plan.which
            if not which:   # "cancel the timer": fine when there's only one
                mine = [t for t in self.timers.items.values() if t["cid"] == cid]
                if len(mine) != 1:
                    return None
                which = str(mine[0]["id"])
            r = self.timers.cancel(cid, which)
            return None if r.startswith("error") else f"{r[0].upper()}{r[1:]}."
        if plan.kind == "calc":
            r = web.calc(plan.expr)
            return None if r.startswith("error") else f"{plan.spoken} = **{r.rsplit(' = ', 1)[-1]}**"
        return None

    def _done_text(self, plan: fast.Plan, record: ActionRecord, result: str) -> str:
        svc, o = plan.action.split(".", 1)[1], plan.options
        names = record.targets
        if not names:   # a script run by name: script.goodnight
            entry = self.catalog.get(plan.action)
            names = [entry.title if entry and entry.title else svc.replace("_", " ")]
        who, be = _names(names), ("are" if len(names) > 1 else "is")
        if plan.action.startswith(("script.", "scene.")):
            text = f"Done, ran {who}."
        elif svc == "turn_off":
            text = f"Done, {who} {be} off."
        elif svc == "turn_on" and "brightness_pct" in o:
            text = f"Done, {who} set to {o['brightness_pct']}% brightness."
        elif svc == "turn_on":
            text = f"Done, {who} {be} on."
        elif svc == "toggle":
            text = f"Done, toggled {who}."
        elif svc == "set_percentage":
            text = f"Done, {who} set to {o['percentage']}%."
        elif svc == "volume_set":
            text = f"Done, {who} volume set to {round(float(o['volume_level']) * 100)}%."
        else:
            text = f"Done: {plan.action} on {who}."
        if "hasn't reported" in result:
            text += " It hasn't reported the new state yet, so give it a moment."
        return text

    def _observe(self, cid: str, text: str, action: ActionRecord) -> None:
        entry = self.catalog.get(action.action) if self.catalog else None
        if entry is None or self._risky(action.action, entry.domain, action.entity_ids):
            return
        pattern = self._learned.observe(text, action.action, action.entity_ids, action.options, self.home)
        if pattern:
            self._last_pattern[cid] = (pattern, time.time())

    async def _invoke(self, agent, messages: list, turn: Turn) -> dict:
        """Run a LangChain agent, turning model-server failures into LLMError."""
        try:
            return await agent.ainvoke({"messages": messages}, context=turn)
        except openai.APIConnectionError as e:   # includes timeouts
            raise LLMError(f"Model server isn't reachable at {self.llm_url}: {e}") from e
        except openai.APIStatusError as e:
            raise LLMError(f"Model server error {e.status_code}: {str(e.message)[:300]}") from e
        except ollama.ResponseError as e:
            raise LLMError(f"Ollama error {e.status_code}: {str(e.error)[:300]}") from e
        except (httpx.ConnectError, ConnectionError) as e:
            raise LLMError(f"Ollama isn't reachable at {self.llm_url}: {e}") from e

    def _make_model(self, mode: Mode, think: bool) -> BaseChatModel:
        """The chat model for one mode. Tests replace this with a fake."""
        # think, tools and temperature are per-request on both servers: none of them reloads the model.
        if self.openai_api:
            # Qwen's chat template reads enable_thinking; it must be an explicit False or Qwen
            # thinks by default (about 3x slower). Strata takes any API key.
            return _ReasoningChatOpenAI(
                model=self.model, base_url=self.llm_url, temperature=mode.temperature,
                api_key=os.environ.get("HA_AGENT_LLM_KEY") or "not-needed",
                timeout=300, max_retries=1,
                extra_body={"chat_template_kwargs": {"enable_thinking": think}})
        return ChatOllama(model=self.model, base_url=self.llm_url, temperature=mode.temperature,
                          reasoning=think, keep_alive="30m")

    def _agent(self, mode_name: str, think: bool):
        """One compiled LangChain agent per (mode, thinking), built on first use."""
        key = (mode_name, think)
        if key not in self._agents:
            mode = MODES[mode_name]
            middleware: list[AgentMiddleware] = [_Steps()]
            if self.max_tool_calls is not None:
                middleware.extend([
                    ToolCallLimitMiddleware(run_limit=self.max_tool_calls, exit_behavior="continue"),
                    ModelCallLimitMiddleware(run_limit=self.max_tool_calls + 3, exit_behavior="end"),
                ])
            middleware.append(_ToolDiscovery(self, mode))
            self._agents[key] = create_agent(
                self._make_model(mode, think),
                tools=[self._tools[n] for n in self._mode_tools(mode)],
                system_prompt=mode.system,
                context_schema=Turn,
                middleware=middleware,
            )
        return self._agents[key]

    def _mode_tools(self, mode: Mode) -> list[str]:
        return [*mode.searches, *(n for n in mode.tools if n != "search_docs" or self.docs is not None)]

    def _visible(self, mode: Mode, turn: Turn) -> list[str]:
        return [n for n in self._mode_tools(mode) if n in mode.searches or n in turn.discovered]

    def _can_search_docs(self, turn: Turn) -> bool:
        if self.docs is None:
            return False
        if turn.user_id is None and not turn.conversation_id.startswith("discord:"):
            return True
        return self.files.allows_index(self.docs.folder, turn.conversation_id, turn.user_id, turn.is_dm)

    def _tool_available(self, name: str, turn: Turn) -> bool:
        if name == "search_docs":
            return self._can_search_docs(turn)
        if name == "request_folder_access":
            return bool(turn.approve_folder and self.folder_approver_ids and turn.user_id
                        and turn.user_id.isascii() and turn.user_id.isdecimal()
                        and turn.conversation_id.startswith("discord:"))
        if name == "ask_user":
            return bool(turn.ask_user and turn.user_id)
        return True

    def _discover(self, search: str, query: str, turn: Turn) -> str:
        turn.reply.tool_calls += 1
        result = []
        if search == "search_home":
            names = ["status"]
            query_words = set(words(query))
            read_only = (query.strip().lower() == "status" or
                         bool(query_words & {"status", "state", "temperature", "humidity", "reading"})
                         and not bool(query_words & {"set", "change", "turn", "switch", "toggle"}))
            if not read_only:
                exact = self.catalog.get(query)
                matches = [exact] if exact else self.catalog.find(query)
                if matches:
                    names.append("use")
                    turn.home_actions.update(entry.name for entry in matches)
                    result.extend(f"- {entry.line()}" for entry in matches)
        else:
            allowed = set(MODES[turn.mode_name].tools)
            names = search_matches(query, [n for n in SEARCH_TOOLS[search] if n in allowed
                                           and self._tool_available(n, turn)])
        turn.discovered.update(names)
        for name in names:
            description, schema = SPECS[name]
            args = ", ".join(key if field.is_required() else key + "?"
                             for key, field in schema.model_fields.items())
            result.append(f"{name}({args}) — {description}")
        if not result:
            return "No tool matched. Try a specific operation or use a different search."
        return "Available on your next step:\n" + "\n".join(result)

    async def _recall(self, turn: Turn, text: str) -> str:
        if not text.strip():
            return ""

        async def bounded(work):
            try:
                return await asyncio.wait_for(work, timeout=3)
            except (TimeoutError, memory.EmbedError, OSError, sqlite3.Error):
                return []

        notes, exchanges = await asyncio.gather(
            bounded(self.notes.recall(text[:1600], turn.note_scope, limit=3)),
            bounded(self.conversations.recall(turn.conversation_id, text[:1600],
                                              recent=max(self.history_turns, 0), limit=3)),
        )
        recalled_ids = {entry["id"] for entry in notes}
        preferences = [entry["text"][:500] for entry in self.notes.preferences(turn.note_scope)
                       if entry["id"] not in recalled_ids]
        if not notes and not exchanges and not preferences:
            return ""
        return "Recalled context (JSON):\n" + json.dumps({
            "saved_memories": [entry["text"][:500] for entry in notes],
            "standing_preferences": preferences,
            "earlier_exchanges": [exchange[:1000] for exchange in exchanges],
        }, ensure_ascii=False)

    def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))
        return self._http

    # ---------- tools ----------
    def _build_tools(self) -> dict[str, StructuredTool]:
        """LangChain tools bound to this agent. Names, descriptions and schemas: tools.SPECS.

        Each tool gets the message's Turn (confirm function + Reply) through ToolRuntime.
        """
        async def status(target: str, runtime: ToolRuntime) -> str:
            runtime.context.device_calls += 1
            return await self._counted(runtime, self._status(target))

        async def search_home(query: str, runtime: ToolRuntime) -> str:
            return self._discover("search_home", query, runtime.context)

        async def search_file_tools(query: str, runtime: ToolRuntime) -> str:
            return self._discover("search_file_tools", query, runtime.context)

        async def search_assistant(query: str, runtime: ToolRuntime) -> str:
            return self._discover("search_assistant", query, runtime.context)

        async def use(action: str, runtime: ToolRuntime, target: str | None = None,
                      options: dict | None = None) -> str:
            turn = runtime.context
            turn.device_calls += 1
            return await self._counted(runtime, self._use(action, target, options or {},
                                                          turn.confirm, turn.reply))

        async def web_search(query: str, runtime: ToolRuntime) -> str:
            return await self._counted(runtime, web.web_search(query))

        async def open_url(url: str, runtime: ToolRuntime, page: int = 1, find: str = "") -> str:
            return await self._counted(runtime, web.open_url(url, self._session(), page, find))

        async def days_between(start: str, runtime: ToolRuntime, end: str = "") -> str:
            return await self._counted(runtime, _ready(everyday.days_between(start, end)))

        async def date_add(date: str, runtime: ToolRuntime, days: int = 0, weeks: int = 0,
                           months: int = 0, years: int = 0) -> str:
            return await self._counted(runtime, _ready(everyday.date_add(date, days, weeks, months, years)))

        async def time_in(to_zone: str, runtime: ToolRuntime, time: str = "now",
                          from_zone: str = "local") -> str:
            return await self._counted(runtime, _ready(everyday.time_in(time, from_zone, to_zone)))

        async def convert(value: float, from_unit: str, to_unit: str, runtime: ToolRuntime) -> str:
            return await self._counted(runtime, _ready(everyday.convert(value, from_unit, to_unit)))

        async def calc(expression: str, runtime: ToolRuntime) -> str:
            return await self._counted(runtime, _ready(web.calc(expression)))

        async def save_note(text: str, runtime: ToolRuntime, preference: bool = False) -> str:
            turn = runtime.context
            turn.memory_management = True
            return await self._counted(runtime, self.notes.save(text, turn.speaker, scope=turn.note_scope,
                                                              preference=preference))

        async def search_notes(query: str, runtime: ToolRuntime) -> str:
            turn = runtime.context
            turn.memory_management = True
            return await self._counted(runtime, self.notes.search(query, scope=turn.note_scope))

        async def list_notes(runtime: ToolRuntime, contains: str = "") -> str:
            turn = runtime.context
            turn.memory_management = True
            return await self._counted(runtime, _ready(self.notes.list(turn.note_scope, contains)))

        async def edit_note(note_id: int, text: str, runtime: ToolRuntime) -> str:
            turn = runtime.context
            turn.memory_management = True
            return await self._counted(runtime, self.notes.edit(note_id, text, turn.note_scope))

        async def delete_note(note_id: int, runtime: ToolRuntime) -> str:
            turn = runtime.context
            turn.memory_management = True
            return await self._counted(runtime, self.notes.delete(note_id, turn.note_scope))

        async def search_past_chat(query: str, runtime: ToolRuntime) -> str:
            turn = runtime.context
            turn.memory_management = True
            turn.reply.tool_calls += 1
            try:
                hits = await self.conversations.recall(turn.conversation_id, query)
            except (memory.EmbedError, OSError, sqlite3.Error):
                return "error: conversation search is temporarily unavailable"
            return "\n\n".join(hits) if hits else "No matching exchanges in this conversation."

        async def search_docs(query: str, runtime: ToolRuntime) -> str:
            if not self._can_search_docs(runtime.context):
                return "error: the indexed documents folder is unavailable in this conversation"
            return await self._counted(runtime, self.docs.search(query))

        async def set_timer(duration: str, runtime: ToolRuntime, label: str = "") -> str:
            turn = runtime.context
            turn.timer_calls += 1
            return await self._counted(runtime, _ready(
                self.timers.add(turn.conversation_id, duration, label, turn.speaker)))

        async def list_timers(runtime: ToolRuntime, label: str = "") -> str:
            runtime.context.timer_calls += 1
            return await self._counted(runtime, _ready(
                self.timers.list(runtime.context.conversation_id, label)))

        async def cancel_timer(which: str, runtime: ToolRuntime) -> str:
            runtime.context.timer_calls += 1
            return await self._counted(runtime, _ready(
                self.timers.cancel(runtime.context.conversation_id, which)))

        async def file_operation(runtime: ToolRuntime, operation: str, *args):
            turn = runtime.context
            turn.reply.tool_calls += 1
            return await asyncio.to_thread(self.files.run, turn.conversation_id, turn.user_id,
                                           turn.is_dm, turn.attachments, operation, *args)

        async def list_files(runtime: ToolRuntime, path: str = ".") -> str:
            return await file_operation(runtime, "list_files", path)

        async def find_files(query: str, runtime: ToolRuntime, path: str = ".") -> str:
            return await file_operation(runtime, "find_files", path, query)

        async def search_file_contents(query: str, runtime: ToolRuntime, path: str = ".") -> str:
            return await file_operation(runtime, "search_file_contents", path, query)

        async def read_file(path: str, runtime: ToolRuntime, start_line: int = 1, max_lines: int = 80) -> str:
            return await file_operation(runtime, "read_file", path, start_line, max_lines)

        async def write_file(path: str, content: str, runtime: ToolRuntime) -> str:
            return await file_operation(runtime, "write_file", path, content)

        async def edit_file(path: str, old: str, new: str, runtime: ToolRuntime) -> str:
            return await file_operation(runtime, "edit_file", path, old, new)

        async def copy_file(source: str, destination: str, runtime: ToolRuntime) -> str:
            return await file_operation(runtime, "copy_file", source, destination)

        async def move_file(source: str, destination: str, runtime: ToolRuntime) -> str:
            return await file_operation(runtime, "move_file", source, destination)

        async def send_file(path: str, runtime: ToolRuntime) -> str:
            result = await file_operation(runtime, "send_file", path)
            if isinstance(result, str):
                return result
            filename, data = result
            reply = runtime.context.reply
            if len(reply.files) >= MAX_ATTACHMENTS:
                return "error: the reply already includes four files"
            reply.files.append(ReplyFile(filename, data))
            return f"Attached {filename} to this reply."

        async def request_folder_access(path: str, runtime: ToolRuntime,
                                        access: Literal["read", "read_write"] = "read_write") -> str:
            turn = runtime.context
            turn.reply.tool_calls += 1
            if not self._tool_available("request_folder_access", turn):
                return "error: folder approvals are unavailable here"
            if any(ord(char) < 32 for char in path):
                return "error: enter an absolute local folder path"
            folder = Path(path)
            if not folder.is_absolute() or folder.anchor.startswith("\\\\") or ".." in folder.parts:
                return "error: enter an absolute local folder path without parent segments"
            literal = re.escape(path.replace("\\", "/"))
            quoted = r"""(?P<quote>["'\x60])""" + literal + r"(?P=quote)"
            bare = r"""(?<![\w/"'\x60])""" + literal + r"(?=$|[\s),;.!?])"
            pattern = re.compile(quoted if any(char.isspace() for char in path) else f"{quoted}|{bare}",
                                 re.IGNORECASE if os.name == "nt" else 0)
            async with turn.interaction_lock:
                existing = await asyncio.to_thread(self.files.existing_access, folder, access, turn.conversation_id,
                                                   turn.user_id, turn.is_dm)
                if existing:
                    return f"Already authorized for {access}. Use {existing} with the file tools."
                if not any(pattern.search(text.replace("\\", "/")) for text in turn.folder_text):
                    return "error: the requester or approver must mention this exact folder path in the conversation"
                request = FolderGrantRequest(str(folder), access, turn.user_id, turn.conversation_id,
                                             self.folder_approver_ids)
                try:
                    decision = await turn.approve_folder(request)
                except Exception:
                    log.exception("folder approval callback failed")
                    return "Folder approval could not be completed."
                if not isinstance(decision, FolderGrantDecision) or decision.approver_id not in self.folder_approver_ids:
                    return "Folder access was declined or the approval expired."
                if decision.action == "ask":
                    followup = decision.text[:1000].strip()
                    if not followup:
                        return "Folder access was not granted. The approval question was empty."
                    turn.folder_text.append(followup)
                    return ("Folder access is still pending. Answer the approver or request revised approval. "
                            "Approver's message: " + json.dumps(followup, ensure_ascii=False))
                if decision.action != "yes":
                    return "Folder access was declined."
                try:
                    alias = await asyncio.to_thread(self.files.approve, folder, access, turn.user_id,
                                                    turn.conversation_id, turn.is_dm)
                except (OSError, ValueError) as exc:
                    detail = exc.strerror if isinstance(exc, OSError) else str(exc)
                    return f"error: unable to save folder access ({detail or type(exc).__name__})"
                return f"Granted {access} access. Use {alias}: followed by a relative path in file tools."

        async def ask_user(question: str, runtime: ToolRuntime) -> str:
            turn = runtime.context
            turn.reply.tool_calls += 1
            if not self._tool_available("ask_user", turn):
                return "error: interactive clarification is unavailable here. Ask in your reply."
            async with turn.interaction_lock:
                try:
                    answer = await turn.ask_user(AskUserRequest(question, turn.user_id, turn.conversation_id))
                except Exception:
                    log.exception("clarification callback failed")
                    return "The clarification could not be completed. Ask in your reply."
            if answer is True:
                return "The user answered Yes."
            if answer is False:
                return "The user answered No."
            return "The clarification expired without an answer. Ask in your reply if needed."

        async def switch_mode(mode: str, runtime: ToolRuntime) -> str:
            runtime.context.switch_to = mode
            return f"switching to {mode}"

        fns = {"status": status, "use": use, "web_search": web_search,
               "open_url": open_url, "calc": calc, "switch_mode": switch_mode,
               "days_between": days_between, "date_add": date_add, "time_in": time_in, "convert": convert,
               "save_note": save_note, "search_notes": search_notes, "list_notes": list_notes,
               "edit_note": edit_note, "delete_note": delete_note, "search_past_chat": search_past_chat,
               "search_docs": search_docs, "set_timer": set_timer, "list_timers": list_timers,
               "cancel_timer": cancel_timer, "search_home": search_home, "search_file_tools": search_file_tools,
               "search_assistant": search_assistant, "list_files": list_files, "find_files": find_files,
               "search_file_contents": search_file_contents, "read_file": read_file, "write_file": write_file,
               "edit_file": edit_file, "copy_file": copy_file, "move_file": move_file, "send_file": send_file,
               "request_folder_access": request_folder_access, "ask_user": ask_user}
        return {name: _Tool.from_function(
                    coroutine=fns[name], name=name, description=desc, args_schema=schema,
                    # switch_mode ends general's run; _chat restarts the message in the new mode.
                    return_direct=(name == "switch_mode"))
                for name, (desc, schema) in SPECS.items()}

    @staticmethod
    async def _counted(runtime: ToolRuntime, work: Awaitable[str]) -> str:
        runtime.context.reply.tool_calls += 1
        try:
            return await work
        except (HAError, memory.EmbedError) as e:
            return f"error: {e}"

    @staticmethod
    def _args(args) -> dict | None:
        """Tool options as a dict; None when the model sent something that isn't a JSON object."""
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                return None
        if args is None:
            return {}
        return args if isinstance(args, dict) else None

    async def _status(self, target: str) -> str:
        await self.home.refresh()
        ids, problem = self.home.resolve(target)
        if problem:
            return f"error: {problem}"
        hit = self.home.area(target)
        lines = [self.home.line(e) for e in ids[:25]]
        head = f"{hit[0]} ({len(ids)} devices):\n" if hit else ""
        return head + "\n".join(lines)

    @staticmethod
    def _risky(action: str, domain: str, targets: list[str]) -> bool:
        """Does this action ask for confirmation first?"""
        return (action in CONFIRM_ACTIONS or domain in CONFIRM_DOMAINS
                or (action in GENERIC_OPENERS
                    and any(t.split(".", 1)[0] in SECURITY_DOMAINS for t in targets)))

    async def _use(self, action: str, target, options: dict, confirm: ConfirmFn, reply: Reply,
                   entity_ids: list[str] | None = None) -> str:
        """Run an HA action. target is a device/area phrase to look up; entity_ids (the fast path)
        are already-resolved targets and win over it."""
        entry = self.catalog.get(action)
        if not entry:
            close = self.catalog.closest_names(action)
            hint = f" Did you mean: {', '.join(close)}?" if close else " Call search_home first."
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
        if entity_ids:
            targets = list(entity_ids)
            data["entity_id"] = targets
        elif target:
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
        if self._risky(action, entry.domain, targets):
            summary = f"{action} on {', '.join(names) or 'Home Assistant'}" + (f" with {options}" if options else "")
            try:
                allowed = await confirm(summary) is True
            except Exception:   # a broken confirm UI must never mean "yes"
                log.exception("confirm() raised; treating it as declined")
                allowed = False
            if not allowed:
                reply.actions.append(ActionRecord(action, names, options, False, "declined", list(targets)))
                return "The user declined this action. Do not retry it; say it was not done."

        before = self.home.snapshot(targets)
        try:
            resp = await self.ha.call(entry.domain, entry.service, data,
                                      want_response=entry.response != "none")
        except HAError as e:
            reply.actions.append(ActionRecord(action, names, options, False, str(e), list(targets)))
            return f"error: {e}"

        reply.actions.append(ActionRecord(action, names, options, True, "ok", list(targets)))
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
