"""Device lookup: forgiving name matching and short state lines."""
from __future__ import annotations

import difflib
import time

from .ha import HAClient

# Attributes worth showing; everything else is noise for a small model.
_SHOWN_ATTRS = {
    "brightness": lambda v: f"brightness {round(v / 255 * 100)}%",
    "percentage": lambda v: f"speed {v}%",
    "volume_level": lambda v: f"volume {round(v * 100)}%",
    "is_volume_muted": lambda v: "muted" if v else None,
    "media_title": lambda v: f"playing '{v}'",
    "source": lambda v: f"source {v}",
    "temperature": lambda v: f"target {v}°",
    "current_temperature": lambda v: f"now {v}°",
    "hvac_action": lambda v: str(v),
    "unit_of_measurement": None,  # appended to the state instead
}


# Words too common in device names to say "this message is about the house".
_ROUTE_STOP = {"the", "and", "for", "with", "power", "state", "status", "mode", "level", "home",
               "next", "last", "time", "date", "update", "button", "request", "platform", "api",
               "sun", "default", "current", "battery", "signal", "connected", "do", "not", "disturb"}


# Domains whose names say "this message is about the house". Sensors, update entities, weather,
# zones, persons etc. are left out: their names ("Latest Version", "Next Alarm", "Forecast Home")
# are everyday words, and counting them sent questions like "what's new in the latest version of
# pytorch" to home mode.
ROUTE_DOMAINS = {"light", "fan", "switch", "media_player", "climate", "cover", "lock", "vacuum",
                 "humidifier", "water_heater", "remote", "siren", "valve", "scene", "script",
                 "automation", "input_boolean"}


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").replace("'", "").split())


class Home:
    """Cached view of entities and areas. Refreshes at most every `ttl` seconds."""

    def __init__(self, ha: HAClient, ttl: float = 5.0):
        self.ha = ha
        self.ttl = ttl
        self._states: dict[str, dict] = {}
        self._areas: dict[str, list[str]] = {}
        self._at = 0.0

    async def refresh(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._at < self.ttl:
            return
        self._states = {s["entity_id"]: s for s in await self.ha.states()}
        try:
            self._areas = await self.ha.areas()
        except Exception:
            self._areas = {}
        self._at = time.monotonic()

    def device_words(self) -> set[str]:
        """Distinctive lowercase words from device and area names, for mode routing.

        Only devices you can control count (ROUTE_DOMAINS). Possessives ("Thea's Roku TV") are
        dropped so a person's name doesn't count as a device.
        """
        out: set[str] = set()
        names = [self.name_of(e) for e in self._states
                 if e.split(".", 1)[0] in ROUTE_DOMAINS] + list(self._areas)
        for n in names:
            for w in n.lower().split():
                if "'s" in w or "’s" in w:
                    continue
                w = "".join(ch for ch in w if ch.isalnum())
                if len(w) >= 3 and w not in _ROUTE_STOP:
                    out.add(w)
        return out

    def snapshot(self, entity_ids: list[str]) -> dict:
        """State + attributes of these entities, to notice when an action has taken effect."""
        return {e: (self.state_of(e), dict(self._states.get(e, {}).get("attributes") or {}))
                for e in entity_ids}

    def entities(self) -> list[str]:
        """Every known entity id."""
        return list(self._states)

    def area_words(self, entity_id: str) -> set[str]:
        """Lowercase words of the names of the areas this entity is in."""
        return {w for name, ents in self._areas.items() if entity_id in ents
                for w in _norm(name).split()}

    def state_of(self, entity_id: str) -> str:
        return self._states.get(entity_id, {}).get("state", "unknown")

    def name_of(self, entity_id: str) -> str:
        s = self._states.get(entity_id, {})
        return s.get("attributes", {}).get("friendly_name") or entity_id

    def line(self, entity_id: str) -> str:
        s = self._states.get(entity_id)
        if not s:
            return f"{entity_id}: unknown"
        a = s.get("attributes", {})
        state = s["state"]
        if a.get("unit_of_measurement"):
            state += f" {a['unit_of_measurement']}"
        extras = []
        if state not in ("off", "unavailable"):
            for k, fmt in _SHOWN_ATTRS.items():
                if fmt and k in a and a[k] is not None:
                    try:
                        text = fmt(a[k])
                    except (TypeError, ValueError):
                        text = None
                    if text:
                        extras.append(text)
        extra = f" ({', '.join(extras)})" if extras else ""
        return f"{self.name_of(entity_id)} [{entity_id}]: {state}{extra}"

    def area(self, text: str) -> tuple[str, list[str]] | None:
        want = _norm(text)
        for name, ents in self._areas.items():
            if _norm(name) == want:
                return name, [e for e in ents if e in self._states]
        return None

    def resolve(self, text: str, domains: set[str] | None = None) -> tuple[list[str], str | None]:
        """Turn "bed fan" / "Bedroom" / "switch.x" into entity ids.

        Returns (entity_ids, problem). `problem` is a short message for the model when
        nothing (or too much) matched, listing the closest real names so it can retry.
        """
        text = (text or "").strip()
        if not text:
            return [], "no device or area given"
        if text in self._states:
            return [text], None

        def ok(eid: str) -> bool:
            return not domains or eid.split(".", 1)[0] in domains

        hit = self.area(text)
        if hit:
            name, ents = hit
            ents = [e for e in ents if ok(e)]
            if ents:
                return ents, None
            return [], f"area '{name}' has no matching devices"

        # Exact friendly-name match, then contains, then fuzzy.
        want = _norm(text)
        names = {eid: _norm(self.name_of(eid)) for eid in self._states if ok(eid)}
        exact = [e for e, n in names.items() if n == want]
        if exact:
            return exact[:1], None
        contains = [e for e, n in names.items() if want in n or n in want]
        if len(contains) == 1:
            return contains, None
        pool = contains or list(names)
        # Fuzzy matching only fixes typos ("bed fna socket"). It must not turn a device that
        # doesn't exist ("living room lights") into a different one ("bedroom lights"): 0.8 cutoff.
        close = difflib.get_close_matches(want, [names[e] for e in pool], n=3, cutoff=0.8)
        if len(close) == 1 or (close and not contains):
            best = next(e for e in pool if names[e] == close[0])
            return [best], None
        loose = difflib.get_close_matches(want, list(set(names.values())), n=3, cutoff=0.45)
        suggest = [self.name_of(e) for e in (contains or [])][:5] or close or loose
        if suggest:
            return [], f"'{text}' is ambiguous or unknown. Closest: {', '.join(suggest)}"
        return [], f"no device or area called '{text}'"
