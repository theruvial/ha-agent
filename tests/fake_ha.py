"""Offline test: real Qwen, fake Home Assistant. Run:  .venv\\Scripts\\python tests\\fake_ha.py

Records every service call so we can check the model picked the right action/target/options.
"""
import asyncio
import functools
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HA_TOKEN", "fake")

from ha_agent import HAAgent  # noqa: E402

T = {"target": {"entity": {}}}
SERVICES = [
    {"domain": "homeassistant", "services": {
        "turn_on": {"name": "Generic turn on", "description": "Generic action to turn devices on.", **T},
        "turn_off": {"name": "Generic turn off", "description": "Generic action to turn devices off.", **T},
        "toggle": {"name": "Generic toggle", "description": "Generic action to toggle devices.", **T},
        "restart": {"name": "Restart", "description": "Restarts Home Assistant."}}},
    {"domain": "light", "services": {
        "turn_on": {"name": "Turn on", "description": "Turns on one or more lights and adjusts their properties.", **T,
                    "fields": {"advanced_fields": {"collapsed": True, "fields": {
                        "transition": {"selector": {"number": {"min": 0, "max": 300}}}}},
                        "brightness_pct": {"selector": {"number": {"min": 0, "max": 100, "unit_of_measurement": "%"}}},
                        "rgb_color": {"selector": {"color_rgb": {}}},
                        "color_temp_kelvin": {"selector": {"color_temp": {}}}}},
        "turn_off": {"name": "Turn off", "description": "Turns off one or more lights.", **T}}},
    {"domain": "fan", "services": {
        "set_percentage": {"name": "Set speed", "description": "Sets the speed of a fan.", **T,
                           "fields": {"percentage": {"required": True, "selector": {"number": {"min": 0, "max": 100}}}}},
        "oscillate": {"name": "Oscillate", "description": "Controls the oscillation of a fan.", **T,
                      "fields": {"oscillating": {"required": True, "selector": {"boolean": {}}}}},
        "turn_off": {"name": "Turn off", "description": "Turns fan off.", **T}}},
    {"domain": "media_player", "services": {
        "volume_set": {"name": "Set volume", "description": "Sets the volume level.", **T,
                       "fields": {"volume_level": {"required": True, "selector": {"number": {"min": 0, "max": 1}}}}},
        "media_pause": {"name": "Pause", "description": "Pauses.", **T},
        "select_source": {"name": "Select source", "description": "Sends the media player the command to change input source.", **T,
                          "fields": {"source": {"required": True, "selector": {"text": {}}}}}}},
    {"domain": "switch", "services": {
        "turn_on": {"name": "Turn on", "description": "Turns a switch on.", **T},
        "turn_off": {"name": "Turn off", "description": "Turns a switch off.", **T}}},
    {"domain": "script", "services": {
        "goodnight": {"name": "Goodnight", "description": "Runs the goodnight routine."}}},
    {"domain": "weather", "services": {
        "get_forecasts": {"name": "Get forecasts", "description": "Get weather forecasts.", **T, "response": {"optional": False},
                          "fields": {"type": {"required": True, "selector": {"select": {"options": ["daily", "hourly"]}}}}}}},
]


def st(eid, state, name, **attrs):
    return {"entity_id": eid, "state": state, "attributes": {"friendly_name": name, **attrs}}


STATES = [
    st("switch.bedroom_bed_fan_socket", "on", "Bed Fan Socket"),
    st("fan.air_purifier", "on", "Air Purifier", percentage=100),
    st("light.strip_light", "off", "Strip Light"),
    st("light.bedroom_lights", "on", "Bedroom Lights", brightness=200),
    st("media_player.bedroom_thea_s_roku_tv", "playing", "Thea's Roku TV", volume_level=0.4, source="YouTube"),
    st("weather.home", "cloudy", "Forecast Home", temperature=4),
    st("script.goodnight", "off", "Goodnight"),
    st("sensor.bedroom_temperature", "21.5", "Bedroom Temperature", unit_of_measurement="°C"),
]
AREAS = {"Bedroom": [s["entity_id"] for s in STATES if "bedroom" in s["entity_id"] or s["entity_id"] in
                     ("fan.air_purifier", "light.strip_light")]}

CALLS = []


class FakeHA:
    async def states(self): return STATES
    async def services(self): return SERVICES
    async def areas(self): return AREAS
    async def close(self): pass

    async def call(self, domain, service, data, want_response=False):
        CALLS.append((f"{domain}.{service}", sorted(data.get("entity_id", [])),
                      {k: v for k, v in data.items() if k != "entity_id"}))
        on = {"turn_on": "on", "turn_off": "off"}.get(service)
        for s in STATES:
            if s["entity_id"] in data.get("entity_id", []):
                if on:
                    s["state"] = on
                if "percentage" in data:
                    s["attributes"]["percentage"] = data["percentage"]
                if "brightness_pct" in data:
                    s["attributes"]["brightness"] = round(data["brightness_pct"] * 255 / 100)
                if "volume_level" in data:
                    s["attributes"]["volume_level"] = data["volume_level"]
        if want_response:
            return {"service_response": {"weather.home": {"forecast": [{"datetime": "tomorrow", "condition": "rainy", "temperature": 6}]}}}
        return []


# (prompt, expected action(s) accepted, expected entity id or None, required options subset)
CASES = [
    ("turn off the bed fan", {"homeassistant.turn_off", "switch.turn_off"}, "switch.bedroom_bed_fan_socket", {}),
    ("set the air purifier to 40%", {"fan.set_percentage"}, "fan.air_purifier", {"percentage": 40}),
    ("make the strip light red", {"light.turn_on"}, "light.strip_light", {"rgb_color": [255, 0, 0]}),
    ("turn the roku volume down to 20 percent", {"media_player.volume_set"}, "media_player.bedroom_thea_s_roku_tv", {"volume_level": 0.2}),
    ("run my goodnight script", {"script.goodnight", "script.turn_on", "homeassistant.turn_on"}, None, {}),
    ("is the bedroom light on?", None, None, {}),
    ("what's the temperature in the bedroom?", None, None, {}),
    ("restart home assistant", {"homeassistant.restart"}, None, "declined"),
]


async def main():
    # Model replies can hold emoji; printing them to a cp1252 console or redirected file crashed.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # A scratch data folder, so timers and notes from this run never land in the real one.
    data = tempfile.mkdtemp(prefix="golurk-fake-ha-")
    fired = []
    agent = HAAgent(ha_token="fake", data_dir=data,
                    on_timer=lambda cid, text: fired.append((cid, text)))
    agent.ha = FakeHA()
    agent.home.ha = agent.ha
    await agent.start()
    passed = 0
    for i, (prompt, actions, eid, opts) in enumerate(CASES):
        CALLS.clear()
        asked = []

        async def confirm(summary):
            asked.append(summary)
            return False

        r = await agent.chat(f"t{i}", prompt, confirm=confirm)
        if actions is None:
            ok = not CALLS
        elif opts == "declined":
            ok = bool(asked) and not CALLS
        else:
            ok = any(c[0] in actions and (eid is None or eid in c[1])
                     and all(c[2].get(k) == v for k, v in opts.items()) for c in CALLS)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {prompt!r} ({r.seconds:.1f}s, {r.tool_calls} tools, via {r.routed_by or 'model'})")
        print(f"       calls={CALLS} asked={asked}")
        print(f"       reply={r.text!r}")
    print(f"\n{passed}/{len(CASES)} passed (home actions, starting in general mode)\n")

    # Routing: (message, expected mode). General runs the house itself; only code is a handoff.
    # One shared conversation, so follow-ups count.
    routing = [
        ("what's the capital of France?", "general"),
        ("write a python function that reverses a string", "code"),
        ("turn off the bed fan", "general"),
        ("actually turn it back on", "general"),
        ("give me a quick dinner idea", "general"),
        ("why does my javascript say undefined is not a function", "code"),
        ("is anything still on in the bedroom?", "general"),
        ("make the purifier quieter", "general"),
    ]
    rpass = 0
    for prompt, want in routing:
        CALLS.clear()
        r = await agent.chat("route", prompt)
        ok = r.mode == want
        rpass += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {prompt!r} -> {r.mode} via {r.routed_by or '-'} "
              f"({r.seconds:.1f}s) calls={CALLS}")
        print(f"       reply={r.text[:120]!r}")
    print(f"\n{rpass}/{len(routing)} routed correctly\n")

    # Tool loading: (message, group that must end up loaded, tool that must have run).
    # Each in a fresh conversation, which starts with only the home tools bound.
    loading = [
        ("set a timer for 10 minutes for the pasta", "timers", "set_timer"),
        ("how many days from 2026-01-01 to 2026-03-01?", "math", "days_between"),
        ("what's 17.5% of 2340?", "math", "calc"),
    ]
    ran = []

    def recorded(name, fn):
        @functools.wraps(fn)   # keeps the signature LangChain reads to inject the runtime
        async def run(*args, **kwargs):   # note every tool the model runs
            ran.append(name)
            return await fn(*args, **kwargs)
        return run

    for name, t in agent._tools.items():
        t.coroutine = recorded(name, t.coroutine)
    # This part checks that the model loads tool groups; the fast path would answer first.
    agent.fast_path = False
    lpass = 0
    for i, (prompt, group, tool) in enumerate(loading):
        ran.clear()
        r = await agent.chat(f"load{i}", prompt)
        loaded = agent.loaded_groups(f"load{i}")
        ok = group in loaded and tool in ran
        lpass += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {prompt!r} ({r.seconds:.1f}s, {r.tool_calls} tools) "
              f"loaded={sorted(loaded)} ran={ran}")
        print(f"       reply={r.text[:120]!r}")
    print(f"\n{lpass}/{len(loading)} loaded and used the right tool")
    await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
