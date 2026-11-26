"""What each tool looks like to the model: name, description and argument schema.

The behaviour lives in HAAgent (agent.py), which binds these to its own methods. LangChain turns
the pydantic models into the JSON schema Ollama sends to Qwen, and validates the model's
arguments against them before a tool runs: a bad call comes back to the model as an error.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


def model_schema(args: type[BaseModel]) -> dict:
    """The JSON schema the model reads for a tool's arguments, trimmed: no titles, an optional
    field shows as its plain type (no anyOf-with-null, no "default": null), and an open object
    drops "additionalProperties": true. Validation still uses the full pydantic model. Every
    loaded tool's schema goes with every request, so this comes off every model call."""
    schema = args.model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
        types = prop.get("anyOf")
        if types and len(types) == 2 and {"type": "null"} in types:
            prop.pop("anyOf")
            prop.update(next(t for t in types if t != {"type": "null"}))
        if "default" in prop and prop["default"] is None:
            del prop["default"]
        if prop.get("additionalProperties") is True:
            del prop["additionalProperties"]
    return schema


class StatusArgs(BaseModel):
    target: str = Field(description="Device name or area, e.g. 'Bed Fan' or 'Bedroom'")


class FindArgs(BaseModel):
    what: str = Field(description="What you want to do, e.g. 'set fan speed'")


class UseArgs(BaseModel):
    action: str = Field(description="Action name, e.g. 'fan.set_percentage'")
    target: str | None = Field(None, description="Device name or area. Leave out if the action needs none.")
    options: dict | None = Field(None, description='Action options, e.g. {"percentage": 50}')


class SwitchArgs(BaseModel):
    mode: Literal["code"]


class LoadToolsArgs(BaseModel):
    groups: str = Field(description="Group names from the list in your instructions, comma-separated, "
                                    "e.g. 'timers' or 'web, math'")


class SearchArgs(BaseModel):
    query: str = Field(description="What to search for, e.g. 'Home Assistant 2026.11 new features'")


class UrlArgs(BaseModel):
    url: str
    page: int = Field(1, description="Which part of a long page, 1 first")
    find: str = Field("", description="Optional word or phrase: return only the passages around it")


class DaysArgs(BaseModel):
    start: str = Field(description="e.g. '2026-08-17' or 'today'; a date without a year is its next occurrence")
    end: str = Field("", description="Leave out for today")


class DateAddArgs(BaseModel):
    date: str = Field(description="e.g. '2026-08-17' or 'today'")
    days: int = 0
    weeks: int = 0
    months: int = 0
    years: int = 0


class TimeInArgs(BaseModel):
    time: str = Field("now", description="e.g. '15:00', '2026-08-17 15:00' or 'now'")
    from_zone: str = Field("local", description="'local', a city, or a zone like 'America/New_York'")
    to_zone: str = Field(description="A city or zone like 'Europe/London' or 'Tokyo'")


class ConvertArgs(BaseModel):
    value: float
    from_unit: str = Field(description="e.g. 'miles', 'F', 'lb', 'cups', 'GB'")
    to_unit: str


class CalcArgs(BaseModel):
    expression: str


class NoteArgs(BaseModel):
    text: str = Field(description="The fact to keep, written so it makes sense on its own later, "
                                  "e.g. 'The spare house key is under the blue flowerpot'")


class NoteSearchArgs(BaseModel):
    query: str = Field(description="What to look for, e.g. 'spare key'")


class NoteIdArgs(BaseModel):
    note_id: int = Field(description="The note number from search_notes")


class TimerArgs(BaseModel):
    duration: str = Field(description="How long, as the user said it: '10 min', '1h30m', 'half an hour', "
                                      "or an end time like 'at 1730'")
    label: str = Field("", description="What it's for, e.g. 'pasta'")


class ListTimersArgs(BaseModel):
    # A tool with no arguments at all doesn't get its runtime injected by LangChain.
    label: str = Field("", description="Only timers whose label contains this; leave out for all")


class CancelTimerArgs(BaseModel):
    which: str = Field(description="Timer number or label from list_timers, or 'all'")


class DocsArgs(BaseModel):
    query: str = Field(description="A question or topic, e.g. 'dishwasher error E24'")


# name -> (description, args schema)
SPECS: dict[str, tuple[str, type[BaseModel]]] = {
    "status": ("Get the current state of a device or every device in an area.", StatusArgs),
    "find": ("Search everything Home Assistant can do. Returns up to 5 actions, one per line.", FindArgs),
    "use": ("Run a Home Assistant action on a device or area.", UseArgs),
    "switch_mode": ("Hand this message to the code mode, for writing, explaining or fixing code.",
                    SwitchArgs),
    "load_tools": ("Load tool groups listed in your instructions; their tools work from your next step.",
                   LoadToolsArgs),
    "web_search": ("Search the web. Returns up to 5 results: title, link and a short snippet.", SearchArgs),
    "open_url": ("Read a web page's text, one part at a time. Use it on a link from web_search when the "
                 "snippet isn't enough; use find to jump to the part you need.", UrlArgs),
    "days_between": ("Exact time between two dates: days, weeks, and years/months/days. Use for ages, "
                     "countdowns and 'how long since'.", DaysArgs),
    "date_add": ("The date N days/weeks/months/years after (or before, with negatives) a date, with "
                 "its weekday. With nothing to add, it just names the weekday.", DateAddArgs),
    "time_in": ("Convert a time between time zones (handles daylight saving).", TimeInArgs),
    "convert": ("Convert units: length, weight, volume, cooking measures, area, speed, temperature, "
                "data size, time. Not currency.", ConvertArgs),
    "calc": ("Calculate a math expression exactly, e.g. '17.5 * 12 / 100' or 'sqrt(2) ^ 3'.", CalcArgs),
    "save_note": ("Save a fact the user wants remembered, for any later conversation.", NoteArgs),
    "search_notes": ("Search saved notes by meaning. Returns matching notes with their numbers.",
                     NoteSearchArgs),
    "delete_note": ("Delete a saved note by its number (from search_notes).", NoteIdArgs),
    "search_docs": ("Search the user's own documents folder by meaning. Returns passages with "
                    "their file names.", DocsArgs),
    "set_timer": ("Start a timer. When it ends, the user gets a message in this chat.", TimerArgs),
    "list_timers": ("List running timers with the time left.", ListTimersArgs),
    "cancel_timer": ("Cancel a running timer.", CancelTimerArgs),
}
