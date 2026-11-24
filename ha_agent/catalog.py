"""Everything HA can do, flattened into short entries a small model can read.

HA's /api/services returns big nested JSON (selectors, sections, translations).
Each service becomes one Entry whose `line()` is a single plain sentence:

    fan.set_percentage - Set fan speed. options: percentage (0-100)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Option:
    key: str
    hint: str          # "(0-100)", "(true/false)", "(text)" ...
    required: bool
    description: str


@dataclass
class Entry:
    name: str                      # "fan.set_percentage"
    domain: str                    # "fan"
    service: str                   # "set_percentage"
    title: str                     # "Set speed"
    description: str               # "Sets the speed of a fan."
    options: dict[str, Option] = field(default_factory=dict)
    has_target: bool = False       # takes entity/area targets
    response: str = "none"         # "none" | "optional" | "only"
    words: set[str] = field(default_factory=set)   # lowercase search words, filled by Catalog

    def line(self) -> str:
        desc = self.description or self.title or self.service.replace("_", " ")
        desc = desc.rstrip(".") + "."
        parts = [f"{self.name} - {desc}"]
        if self.options:
            opts = ", ".join(
                f"{o.key}{' ' + o.hint if o.hint else ''}{'' if o.required else '?'}"
                for o in self.options.values()
            )
            parts.append(f"options: {opts}")
        if self.has_target:
            parts.append("needs a device or area")
        return " ".join(parts)


def _hint(selector: dict | None) -> str:
    """Turn an HA selector into a few characters the model understands."""
    if not selector:
        return ""
    kind, cfg = next(iter(selector.items()))
    cfg = cfg or {}
    if kind == "number":
        lo, hi = cfg.get("min"), cfg.get("max")
        unit = cfg.get("unit_of_measurement") or ""
        if lo is not None and hi is not None:
            return f"({lo:g}-{hi:g}{unit})"
        return "(number)"
    if kind == "boolean":
        return "(true/false)"
    if kind == "select":
        opts = [o["value"] if isinstance(o, dict) else o for o in cfg.get("options", [])]
        return f"({'/'.join(map(str, opts[:8]))}{'/...' if len(opts) > 8 else ''})" if opts else "(text)"
    if kind in ("color_rgb",):
        return "([r,g,b])"
    if kind in ("color_temp",):
        return "(kelvin)"
    if kind in ("time",):
        return "(HH:MM:SS)"
    if kind in ("entity", "device", "area"):
        return f"({kind})"
    if kind in ("object",):
        return "(object)"
    return "(text)"


def _flatten_fields(fields: dict) -> dict[str, dict]:
    """HA groups some fields into collapsible sections ({"advanced_fields": {"fields": {...}}})."""
    out: dict[str, dict] = {}
    for key, f in (fields or {}).items():
        if isinstance(f, dict) and "fields" in f and "selector" not in f:
            out.update(_flatten_fields(f["fields"]))
        else:
            out[key] = f or {}
    return out


_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class Catalog:
    def __init__(self, services_json: list[dict]):
        self.entries: dict[str, Entry] = {}
        for dom in services_json:
            domain = dom["domain"]
            for service, info in dom.get("services", {}).items():
                info = info or {}
                opts = {}
                for key, f in _flatten_fields(info.get("fields", {})).items():
                    opts[key] = Option(
                        key=key,
                        hint=_hint(f.get("selector")),
                        required=bool(f.get("required")),
                        description=(f.get("description") or f.get("name") or "").strip(),
                    )
                resp = info.get("response")
                e = Entry(
                    name=f"{domain}.{service}",
                    domain=domain,
                    service=service,
                    title=(info.get("name") or "").strip(),
                    description=(info.get("description") or "").strip(),
                    options=opts,
                    has_target="target" in info,
                    response="none" if not resp else ("optional" if resp.get("optional") else "only"),
                )
                e.words = set(words(" ".join([domain, service.replace("_", " "), e.title, e.description,
                                              " ".join(opts)])))
                self.entries[e.name] = e

    def get(self, name: str) -> Entry | None:
        return self.entries.get(name.strip().lower())

    def find(self, query: str, limit: int = 5) -> list[Entry]:
        q = words(query)
        scored = [(score(q, query.lower(), e), e) for e in self.entries.values()]
        scored = [(s, e) for s, e in scored if s > 0]
        scored.sort(key=lambda se: (-se[0], se[1].name))
        return [e for _, e in scored[:limit]]

    def closest_names(self, name: str, limit: int = 3) -> list[str]:
        """For "No such action" errors: suggest real names close to what the model wrote."""
        import difflib
        return difflib.get_close_matches(name.lower(), list(self.entries), n=limit, cutoff=0.5)


def score(query_words: list[str], query: str, entry: Entry) -> float:
    """How well `entry` matches the model's search. 0 means "don't show it".

    query_words: the search split into lowercase words, e.g. ["set", "fan", "speed"]
    query:       the raw lowercase search, e.g. "set fan speed"
    entry:       has .name, .domain, .service, .title, .description, .options and
                 .words (all its searchable lowercase words as a set)
    """
    # Exact or half-remembered action names ("fan.set_percentage", "volume_set") win outright.
    if entry.name in query:
        return 100.0
    if len(entry.service) > 3 and entry.service in query.replace(" ", "_"):
        bonus = 20.0
    else:
        bonus = 0.0

    useful = [w for w in query_words if w not in _STOP]
    if not useful:
        return bonus
    name_words = set(words(entry.domain + " " + entry.service.replace("_", " ")))
    title_words = set(words(entry.title))

    total = 0.0
    for w in useful:
        if w == entry.domain:
            total += 3.0          # the device type is the strongest hint ("fan", "light")
        elif w in name_words:
            total += 2.0          # part of the action name ("speed", "volume")
        elif w in title_words:
            total += 1.5
        elif w in entry.words:
            total += 1.0          # only in the description or option names
        elif len(w) > 3 and any(x.startswith(w[:4]) for x in entry.words):
            total += 0.5          # crude stemming: "dimming" ~ "dim", "colours" ~ "color"
    if total == 0:
        return bonus
    # Long descriptions match many searches by chance; damp them a little.
    return bonus + total / (1 + len(entry.words) / 40)


# Words that carry no meaning for picking an action.
_STOP = {"the", "a", "an", "to", "of", "my", "me", "please", "set", "make", "change", "for",
         "in", "on", "and", "it", "is", "can", "you", "i", "want", "some", "all", "up", "down"}
