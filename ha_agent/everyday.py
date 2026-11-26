"""Everyday tools for general mode: date math, time zones and unit conversion.

Small models get these wrong in their head (days across months, leap years, weekday of a
date, daylight-saving offsets, miles->km factors), so the code does the math and the model
only picks the tool and fills in the values. Idea from Justin's LangChat (datetime_tools.py,
units.py); written fresh here, stdlib only (plus the tzdata package on Windows).

Every function returns a short string and never raises on bad input: an error comes back
as "error: ..." text the model can read and fix.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# ---------- dates ----------
_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H%M", "%Y/%m/%d",
            "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y", "%B %d", "%b %d", "%H:%M", "%H%M")


def _next_occurrence(month: int, day: int, now: datetime) -> datetime:
    """A date written without a year: its next occurrence, today included. "Jan 23" asked in
    November is next January, not ten months ago; Feb 29 waits for the next leap year."""
    today = now.date()
    for year in range(now.year, now.year + 9):
        try:
            candidate = date(year, month, day)
        except ValueError:                         # Feb 29 outside a leap year
            continue
        if candidate >= today:
            return datetime(year, month, day)
    raise ValueError(f"no year has {month}/{day}")


def _parse(text: str, now: datetime | None = None, notes: list[str] | None = None) -> datetime:
    """A date or date-time from common spellings. Raises ValueError with a readable message.
    A date without a year is its next occurrence; when `notes` is given, a line saying which
    year was picked is appended, so the reply can show the assumption."""
    now = now or datetime.now()
    raw = (text or "").strip()
    low = raw.lower()
    if low in ("", "now"):
        return now
    if low == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if low in ("tomorrow", "yesterday"):
        d = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return d + timedelta(days=1 if low == "tomorrow" else -1)
    clean = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", raw.replace(",", " "))
    clean = " ".join(clean.split())
    for fmt in _FORMATS:
        # "March 5" means the next March 5. The parse borrows leap year 2000 so Feb 29 reads:
        # strptime without a year is ambiguous (Feb 29 fails) and warns on Python 3.14+.
        yearless = "%d" in fmt and "%Y" not in fmt
        try:
            dt = datetime.strptime(f"{clean} 2000", f"{fmt} %Y") if yearless else datetime.strptime(clean, fmt)
        except ValueError:
            continue
        if "%d" not in fmt:                        # a bare time means today
            return now.replace(hour=dt.hour, minute=dt.minute, second=0, microsecond=0)
        if yearless:
            dt = _next_occurrence(dt.month, dt.day, now)
            if notes is not None:
                notes.append(f"{raw!r} has no year, so it was taken as the next one, {dt:%Y-%m-%d}")
        return dt
    raise ValueError(f"couldn't read the date {raw!r}; write it like 2026-08-17 or 2026-08-17 14:30")


def _show(dt: datetime) -> str:
    day = dt.strftime("%Y-%m-%d")
    return f"{day} {dt.strftime('%H%M')}" if (dt.hour, dt.minute) != (0, 0) else day


def _add_months(dt: datetime, months: int) -> datetime:
    """Calendar months: Jan 31 + 1 month is Feb 28 (or 29), not March 3."""
    y, m = divmod(dt.month - 1 + months, 12)
    year, month = dt.year + y, m + 1
    return dt.replace(year=year, month=month, day=min(dt.day, calendar.monthrange(year, month)[1]))


def _n(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def days_between(start: str, end: str = "", now: datetime | None = None) -> str:
    notes: list[str] = []
    try:
        a = _parse(start, now, notes)
        b = _parse(end, now, notes) if (end or "").strip() else (now or datetime.now()).replace(
            hour=0, minute=0, second=0, microsecond=0)
    except ValueError as e:
        return f"error: {e}"
    if b < a:
        a, b, sign = b, a, " (the second date is earlier)"
    else:
        sign = ""
    total = b - a
    # years / months / days the way people say ages and countdowns
    years = b.year - a.year - ((b.month, b.day) < (a.month, a.day))
    mark = _add_months(a, 12 * years)
    months = 0
    while _add_months(mark, months + 1) <= b:
        months += 1
    days = (b - _add_months(mark, months)).days
    parts = [_n(n, w) for n, w in ((years, "year"), (months, "month"), (days, "day")) if n]
    hours = total.seconds // 3600
    extra = f" and {hours} hours" if hours else ""
    note = "".join(f" ({n})" for n in notes)
    return (f"From {_show(a)} to {_show(b)}{sign}: {total.days} days{extra} "
            f"({_n(total.days // 7, 'week')} {_n(total.days % 7, 'day')}) = {', '.join(parts) or '0 days'}"
            f"{note}")


def date_add(day: str, days: int = 0, weeks: int = 0, months: int = 0, years: int = 0,
             now: datetime | None = None) -> str:
    notes: list[str] = []
    try:
        base = _parse(day, now, notes)
        out = _add_months(base, 12 * int(years) + int(months)) + timedelta(days=int(days), weeks=int(weeks))
    except (ValueError, OverflowError) as e:
        return f"error: {e}"
    return f"{_show(out)} ({out.strftime('%A')})" + "".join(f" ({n})" for n in notes)


# ---------- time zones ----------
# Common names the model (or the user) is likely to type instead of an IANA zone.
_ZONE_ALIASES = {
    "utc": "UTC", "gmt": "UTC", "zulu": "UTC",
    "eastern": "America/New_York", "et": "America/New_York", "est": "America/New_York", "edt": "America/New_York",
    "central": "America/Chicago", "ct": "America/Chicago", "cst": "America/Chicago", "cdt": "America/Chicago",
    "mountain": "America/Denver", "mt": "America/Denver", "mst": "America/Denver", "mdt": "America/Denver",
    "arizona": "America/Phoenix",
    "pacific": "America/Los_Angeles", "pt": "America/Los_Angeles", "pst": "America/Los_Angeles",
    "pdt": "America/Los_Angeles",
    "new york": "America/New_York", "chicago": "America/Chicago", "denver": "America/Denver",
    "los angeles": "America/Los_Angeles", "la": "America/Los_Angeles", "seattle": "America/Los_Angeles",
    "phoenix": "America/Phoenix", "toronto": "America/Toronto", "vancouver": "America/Vancouver",
    "mexico city": "America/Mexico_City", "sao paulo": "America/Sao_Paulo", "honolulu": "Pacific/Honolulu",
    "anchorage": "America/Anchorage", "london": "Europe/London", "uk": "Europe/London",
    "dublin": "Europe/Dublin", "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "madrid": "Europe/Madrid", "rome": "Europe/Rome", "amsterdam": "Europe/Amsterdam",
    "stockholm": "Europe/Stockholm", "moscow": "Europe/Moscow", "istanbul": "Europe/Istanbul",
    "dubai": "Asia/Dubai", "india": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata",
    "singapore": "Asia/Singapore", "hong kong": "Asia/Hong_Kong", "beijing": "Asia/Shanghai",
    "shanghai": "Asia/Shanghai", "china": "Asia/Shanghai", "tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo",
    "seoul": "Asia/Seoul", "manila": "Asia/Manila", "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne", "perth": "Australia/Perth", "auckland": "Pacific/Auckland",
}


def _zone(name: str):
    key = (name or "").strip()
    if key.lower() in ("", "local", "here", "home"):
        return None, "local"
    key = _ZONE_ALIASES.get(key.lower(), key)
    try:
        return ZoneInfo(key), key
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown time zone {name!r}; use a name like America/New_York or Europe/London")


def time_in(time: str, from_zone: str = "local", to_zone: str = "UTC", now: datetime | None = None) -> str:
    try:
        src, src_name = _zone(from_zone)
        dst, dst_name = _zone(to_zone)
        if (time or "").strip().lower() in ("", "now"):
            aware = datetime.now(src).astimezone(src) if now is None else now.astimezone(src)
        else:
            aware = _parse(time, now).replace(tzinfo=src)
            if src is None:
                aware = aware.astimezone()                 # local: let the OS pick the offset
        out = aware.astimezone(dst) if dst is not None else aware.astimezone()
    except (ValueError, OverflowError) as e:
        return f"error: {e}"
    day = "" if out.date() == aware.date() else f" ({out.strftime('%A')})"
    return (f"{aware.strftime('%Y-%m-%d %H%M')} {src_name} = "
            f"{out.strftime('%Y-%m-%d %H%M')} {dst_name}{day}")


# ---------- units ----------
# unit -> (kind, size in the kind's base unit). Bases: metre, kilogram, litre, square metre,
# metre per second, byte, second. Temperature is handled on its own (offsets, not factors).
_UNITS: dict[str, tuple[str, float]] = {}


def _add(kind: str, size: float, *names: str) -> None:
    for n in names:
        _UNITS[n] = (kind, size)


_add("length", 1e-3, "mm", "millimeter", "millimetre")
_add("length", 1e-2, "cm", "centimeter", "centimetre")
_add("length", 1.0, "m", "meter", "metre")
_add("length", 1e3, "km", "kilometer", "kilometre")
_add("length", 0.0254, "in", "inch", "inches", '"')
_add("length", 0.3048, "ft", "foot", "feet", "'")
_add("length", 0.9144, "yd", "yard")
_add("length", 1609.344, "mi", "mile")
_add("length", 1852.0, "nmi", "nautical mile")
_add("mass", 1e-6, "mg", "milligram")
_add("mass", 1e-3, "g", "gram", "gramme")
_add("mass", 1.0, "kg", "kilogram", "kilo")
_add("mass", 1e3, "t", "tonne", "metric ton")
_add("mass", 0.028349523125, "oz", "ounce")
_add("mass", 0.45359237, "lb", "lbs", "pound")
_add("mass", 6.35029318, "st", "stone")
_add("mass", 907.18474, "ton", "short ton", "us ton")
_add("volume", 1e-3, "ml", "milliliter", "millilitre")
_add("volume", 1.0, "l", "liter", "litre")
_add("volume", 0.00492892159375, "tsp", "teaspoon")
_add("volume", 0.01478676478125, "tbsp", "tablespoon")
_add("volume", 0.0295735295625, "fl oz", "fluid ounce")
_add("volume", 0.2365882365, "cup")
_add("volume", 0.473176473, "pt", "pint")
_add("volume", 0.946352946, "qt", "quart")
_add("volume", 3.785411784, "gal", "gallon")
_add("volume", 1e3, "m3", "cubic meter", "cubic metre")
_add("area", 1e-4, "cm2", "square centimeter")
_add("area", 1.0, "m2", "square meter", "square metre", "sq m")
_add("area", 1e6, "km2", "square kilometer", "sq km")
_add("area", 0.09290304, "ft2", "square foot", "square feet", "sq ft")
_add("area", 2589988.110336, "mi2", "square mile", "sq mi")
_add("area", 4046.8564224, "acre")
_add("area", 1e4, "ha", "hectare")
_add("speed", 1.0, "m/s", "meters per second", "metres per second")
_add("speed", 1 / 3.6, "km/h", "kph", "kmh", "kilometers per hour", "kilometres per hour")
_add("speed", 0.44704, "mph", "miles per hour")
_add("speed", 1852 / 3600, "kn", "knot", "kt")
_add("data", 1 / 8, "bit")
_add("data", 1.0, "byte", "b")
for _i, _p in enumerate(("k", "m", "g", "t", "p"), start=1):
    _add("data", 1000.0 ** _i, f"{_p}b", f"{dict(k='kilo', m='mega', g='giga', t='tera', p='peta')[_p]}byte")
    _add("data", 1024.0 ** _i, f"{_p}ib")
_add("time", 1e-3, "ms", "millisecond")
_add("time", 1.0, "s", "sec", "second")
_add("time", 60.0, "min", "minute")
_add("time", 3600.0, "h", "hr", "hour")
_add("time", 86400.0, "d", "day")
_add("time", 604800.0, "wk", "week")
_add("time", 31557600.0, "yr", "year")        # Julian year, 365.25 days

_TEMPS = {"c": "c", "celsius": "c", "°c": "c", "f": "f", "fahrenheit": "f", "°f": "f",
          "k": "k", "kelvin": "k"}


def _unit(name: str) -> str:
    key = " ".join((name or "").strip().lower().replace("²", "2").replace("³", "3").split())
    for cand in (key, key.rstrip("s"), key[:-2] if key.endswith("es") else key,
                 key.replace("degrees ", "").replace("degree ", "")):
        if cand in _UNITS or cand in _TEMPS:
            return cand
    raise ValueError(f"unknown unit {name!r}")


def _number(x: float) -> str:
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return f"{x:.6g}"


def convert(value: float, from_unit: str, to_unit: str) -> str:
    try:
        a, b, v = _unit(from_unit), _unit(to_unit), float(value)
        if a in _TEMPS or b in _TEMPS:
            if not (a in _TEMPS and b in _TEMPS):
                raise ValueError(f"can't convert {from_unit} to {to_unit}")
            c = {"c": v, "f": (v - 32) * 5 / 9, "k": v - 273.15}[_TEMPS[a]]
            out = {"c": c, "f": c * 9 / 5 + 32, "k": c + 273.15}[_TEMPS[b]]
        else:
            (ka, sa), (kb, sb) = _UNITS[a], _UNITS[b]
            if ka != kb:
                raise ValueError(f"can't convert {from_unit} ({ka}) to {to_unit} ({kb})")
            out = v * sa / sb
    except (ValueError, TypeError) as e:
        hint = " Currency isn't supported; use web_search for exchange rates." if "unknown unit" in str(e) else ""
        return f"error: {e}.{hint}"
    return f"{_number(float(value))} {from_unit.strip()} = {_number(out)} {to_unit.strip()}"
