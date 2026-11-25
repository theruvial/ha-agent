"""Timers: "set a 10 minute timer for the pasta", then a message in the same chat when it ends.

A timer ends long after the reply went out, so the agent can't answer with it. Instead the
host (the Discord cog, the terminal) gives HAAgent an `on_timer(conversation_id, text)`
coroutine, and each timer calls it when it's done. Without one, set_timer refuses rather
than promising an alert nobody will see.

Timers are saved to a JSON file and re-armed on start, so a bot restart doesn't lose them.
One that ended while the bot was down fires on start, saying it's late.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Awaitable, Callable

TimerCallback = Callable[[str, str], Awaitable[None]]   # (conversation_id, message)
MAX_SECONDS = 7 * 24 * 3600
MAX_PER_CONVERSATION = 20
log = logging.getLogger(__name__)

_UNITS = {"d": 86400, "day": 86400, "days": 86400,
          "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
          "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
          "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1}
_WORDS = [(r"\bhalf an? hour\b", "30 min"), (r"\ba quarter (?:of an )?hour\b", "15 min"),
          (r"\b(?:an|a|one) hour\b", "1 hour"), (r"\b(?:a|one) minute\b", "1 min"),
          (r"\b(?:a|one) day\b", "1 day"),
          (r"(\d+(?:\.\d+)?)\s*([a-z]+) and a half\b", lambda m: f"{float(m[1]) + 0.5} {m[2]}"),
          (r"\band\b|,", " ")]
_PART = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]+)")
_CLOCK = re.compile(r"^(?:at\s+)?(\d{1,2})(?::?(\d{2}))?\s*(am|pm)?$")


def parse_duration(text: str, now: datetime | None = None) -> int:
    """Seconds until a timer like '10 minutes', '1h30m', '90s', 'half an hour', 'at 1730'
    or 'at 5:30pm' ends. A bare number is minutes. Raises ValueError with a usable message."""
    now = now or datetime.now()
    t = re.sub(r"^(?:for|in)\s+", "", " ".join((text or "").lower().split()))
    if not t:
        raise ValueError("no duration given")
    m = _CLOCK.match(t)
    # A clock time needs a sign it's one: "at", a colon, am/pm, or four digits like 1730.
    if m and (t.startswith("at ") or ":" in t or m.group(3) or len(m.group(1) + (m.group(2) or "")) == 4):
        hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ampm:
            if not 1 <= hour <= 12:
                raise ValueError(f"'{text}' isn't a valid time")
            hour = hour % 12 + (12 if ampm == "pm" else 0)
        if hour > 23 or minute > 59:
            raise ValueError(f"'{text}' isn't a valid time")
        end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if end <= now:
            end += timedelta(days=1)
        return round((end - now).total_seconds())
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        t += " min"
    for pattern, repl in _WORDS:
        t = re.sub(pattern, repl, t)
    parts = _PART.findall(t)
    if not parts or _PART.sub("", t).strip():   # nothing found, or words left over ("soonish")
        raise ValueError(f"can't read '{text}' as a duration; try '10 min', '1h30m' or 'at 1730'")
    total = 0.0
    for num, unit in parts:
        if unit not in _UNITS:
            raise ValueError(f"unknown time unit '{unit}' in '{text}'; use s, min, h or days")
        total += float(num) * _UNITS[unit]
    return round(total)


def _say(seconds: int) -> str:
    parts = []
    for size, name in ((86400, "d"), (3600, "h"), (60, "min"), (1, "s")):
        if seconds >= size:
            n, seconds = divmod(seconds, size)
            parts.append(f"{n} {name}")
    return " ".join(parts) or "0 s"


class Timers:
    def __init__(self, path: Path, notify: Callable[[], TimerCallback | None]):
        self.path = path
        self._notify = notify               # looked up when a timer fires, so it can be set late
        self.items: dict[int, dict] = {}    # id -> {id, cid, label, due (epoch), by}
        self._tasks: dict[int, asyncio.Task] = {}
        try:
            for t in json.loads(path.read_text(encoding="utf-8")):
                self.items[int(t["id"])] = t
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError) as e:
            log.warning("timers file unreadable, starting empty: %s", e)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self.items.values())), encoding="utf-8")
        os.replace(tmp, self.path)

    def start(self) -> None:
        """Arm every saved timer (call once, inside the event loop)."""
        for tid in self.items:
            if tid not in self._tasks:
                self._arm(tid)

    def stop(self) -> None:
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()

    def _arm(self, tid: int) -> None:
        self._tasks[tid] = asyncio.get_running_loop().create_task(self._run(tid))

    async def _run(self, tid: int) -> None:
        t = self.items[tid]
        wait = t["due"] - time.time()
        late = wait < -5
        await asyncio.sleep(max(0.0, wait))
        if self.items.pop(tid, None) is None:
            return
        self._tasks.pop(tid, None)
        self._save()
        label = f": {t['label']}" if t.get("label") else ""
        text = f"⏰ Timer done{label}"
        if t.get("by"):
            text += f" ({t['by']})"
        if late:
            text += f". It ended at {datetime.fromtimestamp(t['due']).strftime('%H%M')} while I was offline."
        notify = self._notify()
        if notify is None:
            log.warning("timer %s ended but nothing is listening (no on_timer)", tid)
            return
        try:
            await notify(t["cid"], text)
        except Exception:   # a failed send must not kill the other timers
            log.exception("on_timer failed for timer %s", tid)

    def add(self, cid: str, duration: str, label: str = "", by: str | None = None) -> str:
        if self._notify() is None:
            return "error: timers aren't available here (nothing can alert the user). Say so."
        try:
            seconds = parse_duration(duration)
        except ValueError as e:
            return f"error: {e}"
        if seconds < 1 or seconds > MAX_SECONDS:
            return "error: a timer must be between 1 second and 7 days"
        if sum(t["cid"] == cid for t in self.items.values()) >= MAX_PER_CONVERSATION:
            return f"error: {MAX_PER_CONVERSATION} timers are already running here; cancel one first"
        tid = max(self.items, default=0) + 1
        due = time.time() + seconds
        self.items[tid] = {"id": tid, "cid": cid, "label": " ".join(label.split())[:100], "due": due,
                           **({"by": by} if by else {})}
        self._save()
        self._arm(tid)
        name = f" ({self.items[tid]['label']})" if self.items[tid]["label"] else ""
        return f"timer {tid}{name} set for {_say(seconds)}, ends at {datetime.fromtimestamp(due).strftime('%H%M')}"

    def list(self, cid: str, label: str = "") -> str:
        label = label.strip().lower()
        mine = sorted((t for t in self.items.values() if t["cid"] == cid
                       and label in t.get("label", "").lower()), key=lambda t: t["due"])
        if not mine:
            return "no timers running"
        now = time.time()
        return "\n".join(f"timer {t['id']}{' (' + t['label'] + ')' if t.get('label') else ''}: "
                         f"{_say(max(0, round(t['due'] - now)))} left, ends at "
                         f"{datetime.fromtimestamp(t['due']).strftime('%H%M')}" for t in mine)

    def cancel(self, cid: str, which: str) -> str:
        """Cancel by number or label. 'all' cancels every timer in this conversation."""
        which = str(which).strip().lower().removeprefix("timer").strip()
        mine = [t for t in self.items.values() if t["cid"] == cid]
        if which == "all":
            hits = mine
        elif which.isdigit():
            hits = [t for t in mine if t["id"] == int(which)]
        else:
            hits = [t for t in mine if which and which in t.get("label", "").lower()]
        if not hits:
            return f"error: no timer matches '{which}'. Call list_timers to see them."
        if len(hits) > 1 and which != "all":
            return f"error: '{which}' matches {len(hits)} timers; use the number from list_timers"
        for t in hits:
            self.items.pop(t["id"], None)
            task = self._tasks.pop(t["id"], None)
            if task:
                task.cancel()
        self._save()
        return "cancelled " + ", ".join(f"timer {t['id']}" + (f" ({t['label']})" if t.get("label") else "")
                                        for t in hits)
