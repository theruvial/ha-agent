"""What each tool looks like to the model: name, description and argument schema.

The behaviour lives in HAAgent (agent.py), which binds these to its own methods. LangChain turns
the pydantic models into the JSON schema Ollama sends to Qwen, and validates the model's
arguments against them before a tool runs: a bad call comes back to the model as an error.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StatusArgs(BaseModel):
    target: str = Field(description="Device name or area, e.g. 'Bed Fan' or 'Bedroom'")


class FindArgs(BaseModel):
    what: str = Field(description="What you want to do, e.g. 'set fan speed'")


class UseArgs(BaseModel):
    action: str = Field(description="Action name, e.g. 'fan.set_percentage'")
    target: str | None = Field(None, description="Device name or area. Leave out if the action needs none.")
    options: dict | None = Field(None, description='Action options, e.g. {"percentage": 50}')


class SwitchArgs(BaseModel):
    mode: Literal["home", "code"]


class SearchArgs(BaseModel):
    query: str = Field(description="What to search for, e.g. 'Home Assistant 2026.11 new features'")


class UrlArgs(BaseModel):
    url: str


class CalcArgs(BaseModel):
    expression: str


# name -> (description, args schema)
SPECS: dict[str, tuple[str, type[BaseModel]]] = {
    "status": ("Get the current state of a device or every device in an area.", StatusArgs),
    "find": ("Search everything Home Assistant can do. Returns up to 5 actions, one per line.", FindArgs),
    "use": ("Run a Home Assistant action on a device or area.", UseArgs),
    "switch_mode": ("Hand this message to a specialist mode. Use 'home' for anything about smart-home "
                    "devices (lights, fans, TV, sensors, automations, scripts, routines). Use 'code' for "
                    "writing, explaining or fixing code.", SwitchArgs),
    "web_search": ("Search the web. Returns up to 5 results: title, link and a short snippet.", SearchArgs),
    "open_url": ("Read a web page's text. Use it on a link from web_search when the snippet isn't enough.",
                 UrlArgs),
    "calc": ("Calculate a math expression exactly, e.g. '17.5 * 12 / 100' or 'sqrt(2) ^ 3'.", CalcArgs),
}
