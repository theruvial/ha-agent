"""chat(on_step=): one event per model call, tool result and loop branch, as they happen."""
import inspect
import unittest

from helpers import calls, discover, make_agent, say, tool

from ha_agent import HAAgent


def think(text, *tool_calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": list(tool_calls), "thinking": text}


class Steps(unittest.IsolatedAsyncioTestCase):
    async def run_chat(self, *replies, text="what's up", **kwargs):
        agent, fake, ollama = await make_agent(*replies, **{k: v for k, v in kwargs.items()
                                                            if k in ("max_tool_calls", "fast_path")})
        events = []
        chat_args = {k: v for k, v in kwargs.items() if k in ("mode", "think")}
        reply = await agent.chat("c", text, on_step=events.append, **chat_args)
        return reply, events, ollama

    def test_on_step_is_a_real_parameter(self):
        # The cog checks chat's signature for this name before passing it.
        self.assertIn("on_step", inspect.signature(HAAgent.chat).parameters)

    async def test_thinking_and_one_tool(self):
        reply, events, _ = await self.run_chat(
            discover("status"), think("Check the light first.", tool("status", target="Strip Light")),
            say("Strip Light is off."), mode="home")
        self.assertEqual([e["type"] for e in events], ["model", "tool", "model", "tool", "model"])
        first, result, last = events[2:]
        self.assertEqual(first["thinking"], "Check the light first.")
        self.assertEqual([(c["name"], c["args"]) for c in first["calls"]],
                         [("status", {"target": "Strip Light"})])
        self.assertEqual(result["id"], first["calls"][0]["id"])
        self.assertEqual(result["name"], "status")
        self.assertTrue(result["ok"])
        self.assertIn("Strip Light", result["result"])
        self.assertEqual((last["thinking"], last["calls"]), ("", []))
        self.assertEqual(reply.text, "Strip Light is off.")

    async def test_failed_tool_calls_are_not_ok(self):
        cases = {
            "validation error": calls(tool("use", action="light.turn_on", target="Strip Light",
                                           options=[1, 2])),
            "unknown tool": calls(tool("no_such_tool", x=1)),
            "error result": calls(tool("status", target="The Moon")),
        }
        for name, reply in cases.items():
            with self.subTest(name):
                _, events, _ = await self.run_chat(reply, say("sorry"), mode="home")
                tools = [e for e in events if e["type"] == "tool"]
                self.assertEqual(len(tools), 1, events)
                self.assertFalse(tools[0]["ok"], tools[0])

    async def test_a_call_past_the_tool_limit_gets_no_tool_event(self):
        looping = calls(tool("status", target="Strip Light"))
        _, events, _ = await self.run_chat(discover("status"), looping, looping, looping, say("Strip Light is off."),
                                           mode="home", max_tool_calls=3)
        announced = [c["id"] for e in events if e["type"] == "model" for c in e["calls"]]
        finished = [e["id"] for e in events if e["type"] == "tool"]
        self.assertEqual(len(announced), 4)
        self.assertEqual(finished, announced[:3])     # the refused fourth call never ran

    async def test_handoff_sends_a_note_then_the_new_mode_steps(self):
        _, events, _ = await self.run_chat(discover("switch_mode"), calls(tool("switch_mode", mode="code")), say("def f(): ..."),
                                           text="dinner idea?")
        self.assertEqual([e["type"] for e in events], ["model", "tool", "model", "tool", "note", "model"])
        self.assertEqual(events[4]["text"], "Switched to code mode.")

    async def test_device_claim_sends_its_note_in_order(self):
        _, events, _ = await self.run_chat(
            say("I'll turn the lights back on for you."),
            discover("use", action="homeassistant.turn_on"),
            calls(tool("use", action="homeassistant.turn_on", target="Bedroom Lights")), say("On."),
            text="it's too dark in here")
        self.assertEqual([e["type"] for e in events], ["model", "note", "model", "tool", "model", "tool", "model"])
        self.assertIn("device change", events[1]["text"])

    async def test_text_tool_call_sends_its_note(self):
        _, events, _ = await self.run_chat(say("<tool_call><function=lights_off></function></tool_call>"),
                                           say("Off."), text="turn off the bedroom lights")
        self.assertEqual([e["type"] for e in events], ["model", "note", "model"])

    async def test_a_raising_callback_changes_nothing(self):
        script = [discover("status"), think("hmm", tool("status", target="Strip Light")), say("Strip Light is off.")]
        agent, _, plain = await make_agent(*script)
        expected = await agent.chat("c", "what's up", mode="home")

        def boom(_):
            raise RuntimeError("discord fell over")
        agent, _, ollama = await make_agent(*script)
        with self.assertLogs("ha_agent.agent", "ERROR"):
            reply = await agent.chat("c", "what's up", mode="home", on_step=boom)
        self.assertEqual((reply.text, reply.tool_calls, reply.thinking),
                         (expected.text, expected.tool_calls, expected.thinking))
        self.assertEqual(ollama.requests[0][0], plain.requests[0][0])

    async def test_requests_are_identical_with_and_without_on_step(self):
        script = [discover("status"), think("a", tool("status", target="Strip Light")), say("Off.")]
        agent, _, without = await make_agent(*script)
        await agent.chat("c", "what's up", mode="home")
        agent, _, with_steps = await make_agent(*script)
        await agent.chat("c", "what's up", mode="home", on_step=lambda e: None)
        self.assertEqual([(m, r.tools) for m, r in without.requests],
                         [(m, r.tools) for m, r in with_steps.requests])

    async def test_fast_path_sends_nothing(self):
        agent, fake, ollama = await make_agent(fast_path=True)
        events = []
        reply = await agent.chat("c", "turn off the strip light", on_step=events.append)
        self.assertEqual(reply.routed_by, "fast")
        self.assertEqual(ollama.requests, [])
        self.assertEqual(events, [])

    async def test_long_results_are_capped_but_the_model_gets_all_of_it(self):
        from ha_agent.agent import STEP_RESULT_CHARS
        agent, _, ollama = await make_agent(discover("status"), calls(tool("status", target="Strip Light")), say("ok"))

        async def huge(target):
            return "x" * (STEP_RESULT_CHARS + 500)
        agent._status = huge
        events = []
        await agent.chat("c", "what's up", mode="home", on_step=events.append)
        result = next(e for e in events if e["type"] == "tool" and e["name"] == "status")["result"]
        self.assertEqual(len(result), STEP_RESULT_CHARS)
        told = [m["content"] for m in ollama.requests[2][0] if m["role"] == "tool"][-1]
        self.assertEqual(len(told), STEP_RESULT_CHARS + 500)


if __name__ == "__main__":
    unittest.main()
