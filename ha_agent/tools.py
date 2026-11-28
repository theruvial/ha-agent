"""What each tool looks like to the model: name, description and argument schema.

The behaviour lives in HAAgent (agent.py), which binds these to its own methods. LangChain turns
the pydantic models into the JSON schema Ollama sends to Qwen, and validates the model's
arguments against them before a tool runs: a bad call comes back to the model as an error.
"""
from __future__ import annotations

import re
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


class UseArgs(BaseModel):
    action: str = Field(description="Action name, e.g. 'fan.set_percentage'")
    target: str | None = Field(None, description="Device name or area. Leave out if the action needs none.")
    options: dict | None = Field(None, description='Action options, e.g. {"percentage": 50}')


class SwitchArgs(BaseModel):
    mode: Literal["code"]


class ToolSearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=240, description="Describe the specific operation you need")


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
    text: str = Field(description="A durable fact, decision, or preference the user shared, phrased on its own")
    preference: bool = Field(False, description="Mark a standing preference useful across conversations or tasks")


class NoteSearchArgs(BaseModel):
    query: str = Field(description="What to look for, e.g. 'spare key'")


class NoteIdArgs(BaseModel):
    note_id: int = Field(description="The note number from search_notes")


class NoteEditArgs(NoteIdArgs):
    text: str = Field(min_length=1, description="Corrected text to remember")


class NoteListArgs(BaseModel):
    contains: str = Field("", description="Optional text to match in saved memories")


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


class ListFilesArgs(BaseModel):
    path: str = Field(".", description="Relative workspace directory, or '.' for the workspace root")


class FileSearchArgs(ListFilesArgs):
    query: str = Field(min_length=1, max_length=200, description="Literal filename fragment or text to match")


class FilePathArgs(BaseModel):
    path: str = Field(description="Workspace path, authorized folder alias and relative path, or an authorized absolute path")


class ReadFileArgs(FilePathArgs):
    start_line: int = Field(1, ge=1, description="First line to return, starting at 1")
    max_lines: int = Field(80, ge=1, le=200, description="Maximum number of lines to return")


class WriteFileArgs(FilePathArgs):
    content: str = Field(description="Full text of the new file")


class EditFileArgs(FilePathArgs):
    old: str = Field(min_length=1, description="Exact text to replace, including enough context to match once")
    new: str = Field(description="Replacement text, or an empty string to remove the matched text")


class TransferFileArgs(BaseModel):
    source: str = Field(description="Source path, or an attachment reference for copy_file")
    destination: str = Field(description="New file path. Existing files are preserved.")


class FolderAccessArgs(BaseModel):
    path: str = Field(min_length=1, max_length=1000, description="Absolute local folder path supplied by the user")
    access: Literal["read", "read_write"] = Field("read_write", description="Requested access level")


class AskUserArgs(BaseModel):
    question: str = Field(min_length=1, max_length=400, description="A brief question answerable with yes or no")


# name -> (description, args schema)
SPECS: dict[str, tuple[str, type[BaseModel]]] = {
    "status": ("Get the current state of a device or every device in an area.", StatusArgs),
    "use": ("Run a Home Assistant action on a device or area.", UseArgs),
    "switch_mode": ("Hand this message to the code mode, for writing, explaining or fixing code.",
                    SwitchArgs),
    "search_home": ("Discover Home Assistant status or actions. Query a device, area, or action name.", ToolSearchArgs),
    "search_file_tools": ("Discover tools for local files, uploads, or indexed documents. Query a file operation.",
                          ToolSearchArgs),
    "search_assistant": ("Discover web, timer, reminder, memory, date, unit conversion, or calculation tools.",
                         ToolSearchArgs),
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
    "save_note": ("Remember an important user-shared fact, decision, or standing preference in the current memory scope.",
                  NoteArgs),
    "search_notes": ("Search saved notes by meaning. Returns matching notes with their numbers.",
                     NoteSearchArgs),
    "delete_note": ("Delete a saved note by its number (from search_notes).", NoteIdArgs),
    "edit_note": ("Correct a saved memory by its note number.", NoteEditArgs),
    "list_notes": ("List explicit saved memories in the current memory scope.", NoteListArgs),
    "search_past_chat": ("Recall older exchanges in this conversation by meaning.", NoteSearchArgs),
    "search_docs": ("Search the user's own documents folder by meaning. Returns passages with "
                    "their file names.", DocsArgs),
    "set_timer": ("Start a timer. When it ends, the user gets a message in this chat.", TimerArgs),
    "list_timers": ("List running timers with the time left.", ListTimersArgs),
    "cancel_timer": ("Cancel a running timer.", CancelTimerArgs),
    "list_files": ("List files and directories in the conversation workspace.", ListFilesArgs),
    "find_files": ("Find files by a literal filename fragment under a workspace or granted folder.", FileSearchArgs),
    "search_file_contents": ("Search text files for a literal phrase under a workspace or granted folder.", FileSearchArgs),
    "read_file": ("Read a range of numbered lines in a workspace text file.", ReadFileArgs),
    "write_file": ("Create a new workspace text file. Existing files are kept.", WriteFileArgs),
    "edit_file": ("Replace one uniquely matching block in an existing workspace text file.", EditFileArgs),
    "copy_file": ("Copy a file or current upload to a new file.", TransferFileArgs),
    "move_file": ("Move or rename a text file to a new path.", TransferFileArgs),
    "send_file": ("Attach a workspace file to the reply for the user to download.", FilePathArgs),
    "request_folder_access": ("Request approval for a local folder path supplied by the user.", FolderAccessArgs),
    "ask_user": ("Ask the original requester a yes-or-no clarification and wait for their answer.", AskUserArgs),
}


_TERMS = {
    "list_files": "list browse directory folder folders workspace aliases grants authorized files",
    "find_files": "find filenames filename name named locate path matching files",
    "search_file_contents": "search contents grep literal text string inside files",
    "search_docs": "semantic documents manuals meaning knowledge passage indexed rag",
    "read_file": "read open view inspect show file lines attachment upload",
    "write_file": "write create generate new save text file",
    "edit_file": "edit patch replace modify change update file",
    "copy_file": "copy import save duplicate attachment upload file",
    "move_file": "move rename relocate file",
    "send_file": "return send deliver attach download export file edited copy",
    "request_folder_access": "request grant approve authorize approval access external absolute local folder path",
    "ask_user": "ask clarify clarification question yes no confirm uncertain confirmation requester",
    "web_search": "web search internet online weather news current price lookup",
    "open_url": "open read visit url link page website",
    "calc": "arithmetic calculate math sum multiply expression exact numeric",
    "days_between": "days between difference age duration calendar",
    "date_add": "date add subtract weeks months years calendar",
    "time_in": "time timezone zones convert clock",
    "convert": "units convert measurement weight volume temperature distance",
    "save_note": "remember save note memory fact preference important decision durable",
    "search_notes": "search recall find saved facts notes preference memory",
    "list_notes": "list show all saved memories notes remember about me",
    "edit_note": "correct edit update replace memory note",
    "delete_note": "delete forget remove memory note",
    "search_past_chat": "search recall conversation history thread older past chat messages discussed",
    "set_timer": "set start timer reminder countdown remind alarm",
    "list_timers": "list check remaining timer reminder countdown active running",
    "cancel_timer": "cancel stop remove timer reminder countdown",
    "switch_mode": "switch mode code programming specialist handoff",
}


def search_matches(query: str, available: list[str]) -> list[str]:
    """Rank operation names and synonyms without calling a model."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    exact = "_".join(words)
    if exact in available:
        return [exact]
    tokens = set(words)
    matches = []
    for name in available:
        keyword_hits = len(tokens & set(_TERMS[name].split()))
        name_hits = len(tokens & set(name.split("_")))
        score = 2 * name_hits + keyword_hits
        if score:
            matches.append((score, name))
    return [name for _, name in sorted(matches, key=lambda item: (-item[0], item[1]))[:3]]
