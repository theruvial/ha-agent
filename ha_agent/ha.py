"""Thin async client for the Home Assistant REST API."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp


class HAError(Exception):
    """A Home Assistant request failed. The message is short enough to show the model."""


# One template call returns every area with its entities, so status("Bedroom") needs no area API.
_AREAS_TEMPLATE = (
    "{% set ns = namespace(out={}) %}"
    "{% for a in areas() %}"
    "{% set ns.out = dict(ns.out, **{area_name(a): area_entities(a)}) %}"
    "{% endfor %}{{ ns.out | tojson }}"
)


class HAClient:
    def __init__(self, url: str, token: str, session: aiohttp.ClientSession | None = None):
        self.url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._session = session
        self._own_session = session is None

    async def _s(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        return self._session

    async def close(self) -> None:
        if self._own_session and self._session and not self._session.closed:
            await self._session.close()

    async def _request(self, method: str, path: str, body: Any = None, params: dict | None = None) -> Any:
        s = await self._s()
        try:
            async with s.request(method, self.url + path, headers=self._headers,
                                 json=body, params=params) as r:
                text = await r.text()
                if r.status == 401:
                    raise HAError("Home Assistant rejected the token (401). Check HA_TOKEN.")
                if r.status >= 400:
                    # HA puts the useful part (e.g. "expected int for percentage") in the body.
                    try:
                        text = json.loads(text).get("message", text)
                    except (ValueError, AttributeError):
                        pass
                    raise HAError(f"{r.status}: {text[:300]}")
        except aiohttp.ClientError as e:
            raise HAError(f"could not reach Home Assistant: {e}") from e
        except asyncio.TimeoutError as e:   # not a ClientError: the session's total timeout
            raise HAError(f"Home Assistant didn't answer {method} {path} in time") from e
        try:
            return json.loads(text) if text else None
        except ValueError as e:   # e.g. a proxy's HTML login page
            raise HAError(f"Home Assistant sent something that isn't JSON for {path}: {text[:100]!r}") from e

    async def states(self) -> list[dict]:
        return await self._request("GET", "/api/states")

    async def services(self) -> list[dict]:
        return await self._request("GET", "/api/services")

    async def areas(self) -> dict[str, list[str]]:
        raw = await self._request("POST", "/api/template", {"template": _AREAS_TEMPLATE})
        return json.loads(raw) if isinstance(raw, str) else raw

    async def call(self, domain: str, service: str, data: dict, want_response: bool = False) -> Any:
        params = {"return_response": "true"} if want_response else None
        return await self._request("POST", f"/api/services/{domain}/{service}", data, params)
