"""Phrasings learned from the model, so the fast path covers more over time.

When the fast path passes on a message and the model then runs exactly one safe device action,
observe() turns the message into a pattern: the words that named the device become {device},
a number the action used becomes {n}. "kill the bed fan" -> homeassistant.turn_off becomes
"kill {device}". Once the same pattern has led to the same action PROMOTE_AT times, match()
runs it directly, with the device looked up fresh each time.

What is stored is the decision (which action, which options), never an answer or a device's
state. Patterns live in learned.json in the data folder: readable, and safe to edit or delete.

Never learned: messages that point back ("turn it back on"), questions, more than one clause,
risky actions (the agent checks), and options whose numbers aren't in the message (a relative
"make it quieter" became percentage 20 only because it was at 40).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

from .fast import PRONOUNS, SKIP_DOMAINS, Plan, is_simple, normalize, resolve, safe_action

PROMOTE_AT = 2        # the model must agree with itself this many times
MAX_PATTERNS = 500
log = logging.getLogger(__name__)

_ARTICLES = {"the", "my", "our", "a", "an"}
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
# The next message saying the last one went wrong: a learned pattern behind it is dropped.
CORRECTION = re.compile(r"^(?:no|nope|wrong|not that|that's wrong|thats wrong|that's not|"
                        r"thats not|i meant|i said|undo|wait no)\b")


class Learned:
    def __init__(self, path: Path):
        self.path = path
        self.items: dict[str, dict] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.items = {str(k): v for k, v in (data.get("patterns") or {}).items()
                          if isinstance(v, dict) and v.get("action")}
        except FileNotFoundError:
            pass
        except (ValueError, AttributeError, TypeError) as e:
            log.warning("learned phrases file unreadable, starting empty: %s", e)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "patterns": self.items}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    # ---------- learning ----------
    def observe(self, text: str, action: str, entity_ids: list[str], options: dict, home) -> str | None:
        """Count what the model did for this message. Returns the pattern, or None when the message
        or the action can't be learned. Call only for one successful, non-risky action."""
        t = normalize(text)
        if not t or t.endswith("?") or len(t) > 120 or not is_simple(t):
            return None
        words = t.split()
        if set(words) & PRONOUNS:
            return None
        domain = action.split(".", 1)[0]
        if domain in SKIP_DOMAINS or any(e.split(".", 1)[0] in SKIP_DOMAINS for e in entity_ids):
            return None
        if entity_ids:
            span = _device_span(words, entity_ids, home)
            if span is None:
                return None
            i, j = span
            words = words[:i] + ["{device}"] + words[j:]
        pattern = " ".join(words)
        literal, number = {}, None
        for key, value in (options or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                literal[key] = value        # colours, sources, true/false: the same every time
                continue
            if number is not None:
                return None                 # one number slot is enough for plain commands
            found = _find_number(pattern, value)
            if found is None:
                return None                 # computed from the device's state: not learnable
            pattern, scale = found
            number = {"key": key, "scale": scale}
        if pattern.replace("{device}", "").replace("{n}", "").strip() == "":
            return None                     # nothing but the device name: too little to go on
        record = {"action": action, "options": literal, "number": number,
                  "domains": sorted({e.split(".", 1)[0] for e in entity_ids})}
        old = self.items.get(pattern)
        same = old and all(old.get(k) == v for k, v in record.items())
        count = old["count"] + 1 if same else 1
        self.items[pattern] = {**record, "count": count, "seen": time.strftime("%Y-%m-%d %H:%M")}
        if old and not same:
            log.info("learned pattern %r changed its action; counting again", pattern)
        self._trim()
        self._save()
        return pattern

    def reject(self, pattern: str) -> bool:
        """The user corrected what this pattern did: forget it."""
        if self.items.pop(pattern, None) is None:
            return False
        log.info("dropped learned pattern %r after a correction", pattern)
        self._save()
        return True

    def remove(self, pattern: str) -> bool:
        return self.reject(normalize(pattern) if pattern not in self.items else pattern)

    def list(self) -> list[dict]:
        """Every pattern, promoted ones first: {pattern, action, count, promoted, seen}."""
        out = [{"pattern": p, "action": v["action"], "count": v["count"],
                "promoted": v["count"] >= PROMOTE_AT, "seen": v.get("seen", "")}
               for p, v in self.items.items()]
        return sorted(out, key=lambda r: (not r["promoted"], r["pattern"]))

    def _trim(self) -> None:
        while len(self.items) > MAX_PATTERNS:
            unpromoted = [p for p, v in self.items.items() if v["count"] < PROMOTE_AT]
            oldest = min(unpromoted or self.items, key=lambda p: self.items[p].get("seen", ""))
            del self.items[oldest]

    # ---------- using ----------
    def match(self, t: str, home, catalog) -> Plan | None:
        """A Plan from a promoted pattern for this normalized message, or None."""
        for pattern in sorted(self.items, key=len, reverse=True):
            rec = self.items[pattern]
            if rec["count"] < PROMOTE_AT:
                continue
            m = _regex(pattern).fullmatch(t)
            if not m:
                continue
            action = rec["action"]
            if not catalog or catalog.get(action) is None:
                log.info("learned pattern %r: %s no longer exists; dropping it", pattern, action)
                self.items.pop(pattern, None)
                self._save()
                continue
            ids: list[str] = []
            if "{device}" in pattern:
                generic = action.split(".", 1)[0] in ("homeassistant", "script", "scene")
                ids = resolve(home, m["device"], [], None if generic else set(rec["domains"]) or None)
                if not ids:
                    return None
            options = dict(rec.get("options") or {})
            if rec.get("number"):
                n = float(m["n"]) * rec["number"]["scale"]
                options[rec["number"]["key"]] = round(n, 2) if not n.is_integer() else int(n)
            if not safe_action(catalog, action, options):
                return None
            return Plan("use", action, ids, options, source="learned", pattern=pattern)
        return None


def _device_span(words: list[str], entity_ids: list[str], home) -> tuple[int, int] | None:
    """The longest run of words that names exactly these entities, as (start, end).

    Every word in the run must come from the devices' names or areas: Home.resolve() also
    matches text that merely contains a name, so without this "crank the air purifier up to"
    would count as the device and the pattern would be nothing but slots.
    """
    want = sorted(entity_ids)
    allowed = set(_ARTICLES)
    for e in entity_ids:
        allowed |= set(_norm_words(home.name_of(e))) | set(_norm_words(e.split(".", 1)[-1]))
        allowed |= home.area_words(e)
    n = len(words)
    for size in range(n - 1, 0, -1):          # never the whole message: a command needs a verb
        for i in range(0, n - size + 1):
            span = words[i:i + size]
            if set(span) <= _ARTICLES or not set(span) <= allowed:
                continue
            if sorted(resolve(home, " ".join(span), [])) == want:
                # A leading article stays in the slot; resolve strips it from whatever fills the
                # slot later, so "kill {device}" fits "kill my lamp" and "kill the lamp" alike.
                return i, i + size
    return None


def _norm_words(name: str) -> list[str]:
    return normalize(name.replace("_", " ")).split()


def _find_number(pattern: str, value: float) -> tuple[str, float] | None:
    """Swap the number in the message that gave this option value for {n}: (pattern, scale)."""
    for m in _NUMBER.finditer(pattern):
        n = float(m.group())
        for scale in (1, 0.01):               # 0.01: volume_level 0.2 from "20%"
            if abs(n * scale - float(value)) < 1e-9:
                return pattern[:m.start()] + "{n}" + pattern[m.end():], scale
    return None


_REGEX: dict[str, re.Pattern] = {}


def _regex(pattern: str) -> re.Pattern:
    if pattern not in _REGEX:
        rx = re.escape(pattern).replace(r"\{device\}", r"(?P<device>.+?)").replace(r"\{n\}", r"(?P<n>\d+(?:\.\d+)?)")
        _REGEX[pattern] = re.compile(rx)
    return _REGEX[pattern]
