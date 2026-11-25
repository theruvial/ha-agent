"""The fast path: plain commands answered without the model.

"turn off the bed fan" doesn't need a 20-second model run. match() reads the whole message with
a few strict rules (and the phrasings learned from the model, see learn.py) and returns a Plan,
or None when it isn't sure. The agent runs a Plan with the same code the model's tools use
(device lookup, confirmation, settling), so the fast path adds no new way to touch the house.

The rules only take a message they understand completely. Anything with a second clause
("... and ...", "... unless ...") or a device name that doesn't resolve to one clear target goes
to the model, exactly as before.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .timers import parse_duration

# Domains the fast path never acts on, whatever the action: opening or unlocking them asks for
# confirmation, and a misheard command there matters. They go to the model and its confirm step.
SKIP_DOMAINS = {"lock", "cover", "alarm_control_panel", "hassio", "backup", "update", "recorder",
                "system_log"}
# Words that point back at an earlier message: only the last device can say what they mean.
PRONOUNS = {"it", "that", "them", "those", "this", "these"}
SWITCHABLE = {"light", "fan", "switch", "media_player", "climate", "input_boolean", "humidifier",
              "water_heater", "vacuum", "remote", "siren", "automation"}
OFF_LIKE = {"off", "unavailable", "unknown", "standby", "idle", "paused", "closed", "locked"}

_POLITE = re.compile(
    r"^(?:(?:hey|ok|okay|yo|hi)[ ,]+)?(?:(?:please|pls|can you|could you|would you|will you|"
    r"i want you to|i need you to|go ahead and)[ ,]+)*")
_REQUEST = re.compile(r"^(?:(?:hey|ok|okay|yo|hi)[ ,]+)?(?:please|pls|can you|could you|would you|will you)\b")
# A second clause, condition or list: not a plain command any more.
_COMPOUND = re.compile(
    r"[,;]|\b(?:and|then|unless|if|but|when|whenever|after|before|except|or|while|until|"
    r"also|too|again|instead|every|each|tomorrow|tonight)\b")
_ARTICLE = r"(?:(?:the|my|our|a|an)\s+)?"


@dataclass
class Plan:
    """What the fast path will do. kind: use | status | measure | timer_set | timer_list |
    timer_cancel | calc."""
    kind: str
    action: str = ""                    # HA action for "use", e.g. "fan.set_percentage"
    targets: list[str] = field(default_factory=list)   # entity ids (use, status)
    options: dict = field(default_factory=dict)
    asked: str = ""                     # status: the state asked about ("on", "playing")
    duration: str = ""                  # timer_set
    label: str = ""                     # timer_set / timer_list
    which: str = ""                     # timer_cancel
    expr: str = ""                      # calc
    spoken: str = ""                    # calc: how the question put it ("17.5% of 2340")
    source: str = "fast"                # "fast" (a rule) or "learned" (learn.py)
    pattern: str = ""                   # the learned pattern that matched


def normalize(text: str) -> str:
    """Lowercase, one space, straight quotes, no politeness or trailing . or !"""
    t = " ".join((text or "").replace("’", "'").replace("‘", "'").lower().split())
    t = _POLITE.sub("", t).strip()
    t = re.sub(r"(?:\s*\b(?:please|pls|thanks|thank you|thx)\b)+[.!]*$", "", t).strip()
    return t.rstrip(".! ").strip()


def is_simple(text: str) -> bool:
    """One clause: no second action, condition or list."""
    return not _COMPOUND.search(text)


def match(text: str, home, catalog, last: list[str] | None = None, learned=None) -> Plan | None:
    """The Plan for a message, or None to let the model handle it.

    home: Home (resolve, state_of, name_of); catalog: Catalog; last: entity ids of the device this
    conversation last acted on (for "turn it back on"); learned: learn.Learned or None.
    """
    t = normalize(text)
    if not t or len(t) > 120:
        return None
    # "could you turn the fan off?" is a request, not a question.
    question = t.endswith("?") and not _REQUEST.match(" ".join((text or "").lower().split()))
    t = t.rstrip("?").strip()
    calc = _calc(t)
    if calc:
        return calc
    if not is_simple(t):
        return None
    for rule in (_timer, _status, _measure, _switch, _level, _script):
        plan = rule(t, question, home, catalog, last or [])
        if plan:
            return plan
    if learned is not None and not question:
        return learned.match(t, home, catalog)
    return None


# ---------- devices ----------
def resolve(home, words: str, last: list[str], domains: set[str] | None = None) -> list[str]:
    """Entity ids for a device phrase, or [] unless it names one clear thing (or one area)."""
    words = words.strip()
    if words in PRONOUNS:
        ids = list(last)
    else:
        words = re.sub(rf"^{_ARTICLE}", "", words).strip()
        if not words or words in PRONOUNS:
            return []
        ids, problem = home.resolve(words, domains)
        if problem:
            return []
    if not ids or any(i.split(".", 1)[0] in SKIP_DOMAINS for i in ids):
        return []
    if domains and any(i.split(".", 1)[0] not in domains for i in ids):
        return []
    return ids


def safe_action(catalog, action: str, options: dict) -> bool:
    """The action exists and takes these options."""
    entry = catalog.get(action) if catalog else None
    return bool(entry) and entry.domain not in SKIP_DOMAINS and all(k in entry.options for k in options)


_ON_OFF = [
    re.compile(rf"^(?:turn|switch|shut|power|flip)\s+(?P<s>on|off)\s+(?P<d>.+)$"),
    re.compile(rf"^(?:turn|switch|shut|power|flip)\s+(?P<d>.+?)\s+(?:back\s+)?(?P<s>on|off)$"),
    re.compile(rf"^(?P<d>.+?)\s+(?:back\s+)?(?P<s>on|off)$"),
    re.compile(rf"^(?P<s>toggle)\s+(?P<d>.+)$"),
]


def _switch(t, question, home, catalog, last):
    if question:
        return None
    for rx in _ON_OFF:
        m = rx.match(t)
        if not m:
            continue
        # A whole room ("bedroom off") only switches what can be switched, not its sensors.
        ids = [i for i in resolve(home, m["d"], last) if i.split(".", 1)[0] in SWITCHABLE]
        if not ids:
            return None
        service = {"on": "turn_on", "off": "turn_off", "toggle": "toggle"}[m["s"]]
        action = f"homeassistant.{service}"
        return Plan("use", action, ids) if safe_action(catalog, action, {}) else None
    return None


_LEVEL = re.compile(
    rf"^(?:(?:set|turn|put|dim|bring|change|make)\s+)?(?P<d>.+?)\s+(?:(?:down|up)\s+)?"
    rf"(?:to|at)\s+(?P<n>\d{{1,3}})\s*(?:%|percent)$")
_LEVEL_WORD = re.compile(r"\b(?P<w>volume|brightness|speed)\b(?:\s+(?:on|of|for))?")


def _level(t, question, home, catalog, last):
    if question:
        return None
    m = _LEVEL.match(t)
    if not m:
        return None
    n = int(m["n"])
    if n > 100:
        return None
    phrase, want = m["d"], None
    w = _LEVEL_WORD.search(phrase)
    if w:
        want = w["w"]
        phrase = (phrase[:w.start()] + " " + phrase[w.end():]).strip()
    phrase = re.sub(r"\s+'?s$", "", phrase).replace("'s ", " ").strip()
    domains = {"volume": {"media_player"}, "brightness": {"light"}, "speed": {"fan"}}.get(want)
    ids = resolve(home, phrase, last, domains or {"light", "fan", "media_player"})
    if not ids:
        return None
    kinds = {i.split(".", 1)[0] for i in ids}
    if len(kinds) != 1:
        return None
    kind = kinds.pop()
    action, options = {
        "light": ("light.turn_on", {"brightness_pct": n}),
        "fan": ("fan.set_percentage", {"percentage": n}),
        "media_player": ("media_player.volume_set", {"volume_level": round(n / 100, 2)}),
    }[kind]
    return Plan("use", action, ids, options) if safe_action(catalog, action, options) else None


_RUN = re.compile(r"^(?:run|start|activate|trigger|do|play)\s+" + _ARTICLE +
                  r"(?P<n>.+?)(?:\s+(?:script|scene|routine))?$")


def _script(t, question, home, catalog, last):
    if question:
        return None
    m = _RUN.match(t)
    if not m:
        return None
    ids = resolve(home, m["n"], [], {"script", "scene"})
    if len(ids) != 1:
        return None
    domain, obj = ids[0].split(".", 1)
    if domain == "script" and safe_action(catalog, f"script.{obj}", {}):
        return Plan("use", f"script.{obj}")
    action = f"{domain}.turn_on"
    return Plan("use", action, ids) if safe_action(catalog, action, {}) else None


# ---------- questions ----------
_IS = re.compile(r"^(?:is|are)\s+(?P<d>.+?)\s+(?:still\s+)?"
                 r"(?P<s>on|off|running|playing|paused|open|closed|locked|unlocked|idle)$")


def _status(t, question, home, catalog, last):
    m = _IS.match(t)
    if not m:
        return None
    ids = resolve(home, m["d"], last)
    if len(ids) != 1:
        return None
    return Plan("status", targets=ids, asked=m["s"])


def answer_status(home, plan: Plan) -> str | None:
    """'Yes, Bedroom Lights is on (brightness 78%).' or None when the state doesn't say."""
    eid = plan.targets[0]
    state, asked = home.state_of(eid), plan.asked
    if state in ("unknown", "unavailable"):
        return f"{home.name_of(eid)} is {state} right now, so I can't tell."
    if state == asked:
        yes = True
    elif asked in ("on", "running") and state not in OFF_LIKE:
        yes = True
    elif asked in ("on", "running", "off"):
        yes = (asked == "off") == (state in OFF_LIKE)
    else:
        return None
    line = home.line(eid)
    detail = line.split("]: ", 1)[1] if "]: " in line else state
    return f"{'Yes' if yes else 'No'}, {home.name_of(eid)} is {detail}."


# "what's / what / tell me the temperature in the bedroom", "temperature in the bedroom",
# "how warm is (it in) the bedroom", "bedroom temperature". Typed in a hurry, the "'s" goes
# missing ("what the temperature in the bedroom"), so a bare "what" counts too.
_MEASURE = [
    re.compile(r"^(?:(?:what's|what is|whats|what|tell me|how)\s+)?(?:the\s+)?"
               r"(?P<q>temperature|temp|humidity|warm|hot|cold|humid)\s+"
               r"(?:is it\s+)?(?:in|of|at)\s+" + _ARTICLE + r"(?P<w>.+)$"),
    re.compile(r"^how\s+(?P<q>warm|hot|cold|humid)\s+is\s+(?:it\s+in\s+)?" + _ARTICLE + r"(?P<w>.+)$"),
    re.compile(r"^(?:(?:what's|what is|whats|what|tell me)\s+)?" + _ARTICLE +
               r"(?P<w>.+?)(?:'s)?\s+(?P<q>temperature|temp|humidity)$"),
]
_QUANTITY = {"temperature": "temperature", "temp": "temperature", "warm": "temperature",
             "hot": "temperature", "cold": "temperature", "humidity": "humidity", "humid": "humidity"}


def _measure(t, question, home, catalog, last):
    m = next((m for rx in _MEASURE if (m := rx.match(t))), None)
    if not m:
        return None
    q = _QUANTITY[m["q"]]
    where = set(m["w"].replace("'", "").split())
    hits = [e for e in home.entities() if e.startswith("sensor.")
            and q in _words(home.name_of(e)) | _words(e)
            and where <= _words(home.name_of(e)) | _words(e) | home.area_words(e)]
    return Plan("measure", targets=hits) if len(hits) == 1 else None


def _words(s: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("'", "").replace("_", " ")).split())


# ---------- timers ----------
_TIMER_SET = [
    re.compile(r"^(?:set|start|make|create)\s+(?:a|an|me a)?\s*timer\s+for\s+(?P<dur>.+?)"
               r"(?:\s+(?:for|called|named|labelled|labeled)\s+(?:the\s+)?(?P<label>[a-z][\w' -]*))?$"),
    re.compile(r"^(?:set|start|make|create)?\s*(?:a|an|me a)?\s*(?P<dur>\d[\w. ]*?)\s*timer"
               r"(?:\s+(?:for|called|named)\s+(?:the\s+)?(?P<label>[a-z][\w' -]*))?$"),
    re.compile(r"^timer\s+(?:for\s+)?(?P<dur>\d.*?)(?:\s+for\s+(?:the\s+)?(?P<label>[a-z][\w' -]*))?$"),
]
_TIMER_LIST = re.compile(
    r"^(?:(?:list|show)\s+(?:my\s+|the\s+|all\s+)?timers|(?:what|which|any)\s+timers"
    r"(?:\s+(?:are|do i have|have i got))?(?:\s+(?:running|set|going|on))?|timers|my timers|"
    r"how (?:long|much time)(?: is| has)? (?:left|remaining)(?: on (?:the|my) (?P<label>.+?) timer)?)$")
_TIMER_CANCEL = re.compile(
    r"^(?:cancel|stop|delete|clear|remove|kill)\s+(?:the\s+|my\s+)?(?:(?P<all>all)\s+(?:the\s+|my\s+)?timers|"
    r"timer\s+(?P<num>\d+)|(?P<label>[a-z][\w' -]*?)\s+timer|timer)$")


def _timer(t, question, home, catalog, last):
    if "timer" not in t and not t.startswith("how"):
        return None
    m = _TIMER_LIST.match(t)
    if m:
        return Plan("timer_list", label=(m["label"] or "").strip())
    m = _TIMER_CANCEL.match(t)
    if m:
        which = "all" if m["all"] else (m["num"] or (m["label"] or "").strip())
        return Plan("timer_cancel", which=which)   # empty: the only running timer, if there is one
    if question:
        return None
    for rx in _TIMER_SET:
        m = rx.match(t)
        if m:
            dur = m["dur"].strip()
            try:
                parse_duration(dur)
            except ValueError:
                return None
            return Plan("timer_set", duration=dur, label=(m["label"] or "").strip())
    return None


# ---------- arithmetic ----------
_PERCENT_OF = re.compile(r"^(?:what's|what is|whats|calculate|compute)?\s*(?P<p>\d+(?:\.\d+)?)\s*%\s+of\s+"
                         r"(?P<n>\d[\d,]*(?:\.\d+)?)\??$")
_SUM = re.compile(r"^(?:what's|what is|whats|calculate|compute|calc)?\s*"
                  r"(?P<e>[\d.,\s()+\-*/x×÷^]*\d[\d.,\s()+\-*/x×÷^]*)\??$")


def _calc(t: str) -> Plan | None:
    m = _PERCENT_OF.match(t)
    if m:
        n = m["n"].replace(",", "")
        return Plan("calc", expr=f"{m['p']} / 100 * {n}", spoken=f"{m['p']}% of {m['n']}")
    m = _SUM.match(t)
    if m:
        e = " ".join(m["e"].split())
        if not re.search(r"\d\s*[-+*/x×÷^]\s*[\d(]", e) or re.fullmatch(r"\d{1,4}\s*-\s*\d{1,2}\s*-\s*\d{1,2}", e):
            return None   # a bare number, or a date like 2026-01-01
        expr = e.replace("×", "*").replace("x", "*").replace("÷", "/")
        return Plan("calc", expr=expr, spoken=e)
    return None
