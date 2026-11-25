"""Tool loading: general mode sends its core tools, lists the rest, and loads groups on request."""
import unittest

from helpers import calls, make_agent, say, tool

from ha_agent.modes import CORE_GROUPS, GROUPS


def system(request) -> str:
    return request[0][0]["content"]


class ToolLoading(unittest.IsolatedAsyncioTestCase):
    async def test_first_request_has_only_core_tools_and_a_catalog(self):
        agent, _, model = await make_agent(say("hi"))
        await agent.chat("c", "hello")
        offered = set(model.requests[0][1].tools)
        core = {t for g in CORE_GROUPS for t in GROUPS[g].tools}
        self.assertEqual(offered, core | {"switch_mode", "load_tools"})
        text = system(model.requests[0])
        self.assertIn("- timers: ", text)
        self.assertIn("set_timer(duration, label)", text)      # argument names, for direct calls
        self.assertNotIn("Timers: use set_timer", text)         # guidance waits for the load

    async def test_load_tools_adds_the_group_for_the_rest_of_the_conversation(self):
        agent, _, model = await make_agent(
            calls(tool("load_tools", groups="timers, math")), say("Loaded."),
            say("Still here."))
        await agent.chat("c", "I need a timer")
        tool_result = model.requests[1][0][-1]["content"]
        self.assertIn("loaded timers (set_timer, list_timers, cancel_timer)", tool_result)
        after = model.requests[1]
        self.assertIn("set_timer", after[1].tools)
        self.assertIn("calc", after[1].tools)
        self.assertIn("Timers: use set_timer", system(after))
        self.assertNotIn("- timers: ", system(after))
        await agent.chat("c", "thanks")                          # next message: still loaded
        self.assertIn("set_timer", model.requests[2][1].tools)
        self.assertNotIn("set_timer", (await self._fresh_tools(agent, model, "other")))

    async def _fresh_tools(self, agent, model, cid):
        await agent.chat(cid, "hi")
        return model.requests[-1][1].tools

    async def test_prompt_is_identical_between_messages_until_a_load(self):
        # The model server reuses its cached prompt only while the start stays byte-identical.
        agent, _, model = await make_agent(say("a"), say("b"), calls(tool("load_tools", groups="web")),
                                           say("c"))
        for q in ("one", "two", "three"):
            await agent.chat("c", q)
        prompts = [system(r) for r in model.requests]
        tools = [r[1].tools for r in model.requests]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(tools[0], tools[1])
        self.assertEqual(prompts[1], prompts[2])                 # the request that calls load_tools
        self.assertNotEqual(prompts[2], prompts[3])              # changes once, right after it

    async def test_calling_an_unloaded_tool_directly_runs_it_and_loads_its_group(self):
        agent, _, model = await make_agent(calls(tool("calc", expression="6*7")), say("42"))
        reply = await agent.chat("c", "what's 6 times 7")
        self.assertIn("42", model.requests[1][0][-1]["content"])
        self.assertEqual(reply.text, "42")
        self.assertIn("math", agent.loaded_groups("c"))
        self.assertIn("calc", model.requests[1][1].tools)

    async def test_unknown_and_repeated_loads_say_so(self):
        agent, _, model = await make_agent(
            calls(tool("load_tools", groups="cooking")), calls(tool("load_tools", groups="home")), say("ok"))
        await agent.chat("c", "x")
        self.assertIn("no group named cooking", model.requests[1][0][-1]["content"])
        self.assertIn("already loaded", model.requests[2][0][-1]["content"])

    async def test_load_tools_disappears_when_everything_is_loaded(self):
        agent, _, model = await make_agent(
            calls(tool("load_tools", groups=", ".join(GROUPS))), say("ok"))
        await agent.chat("c", "load it all")
        self.assertNotIn("load_tools", model.requests[1][1].tools)
        self.assertNotIn("not loaded yet", system(model.requests[1]))

    async def test_forget_unloads_back_to_the_core(self):
        agent, _, _ = await make_agent(calls(tool("load_tools", groups="web")), say("ok"))
        await agent.chat("c", "x")
        self.assertIn("web", agent.loaded_groups("c"))
        agent.forget("c")
        self.assertEqual(agent.loaded_groups("c"), set(CORE_GROUPS))

    async def test_code_mode_is_unchanged(self):
        agent, _, model = await make_agent(say("print('hi')"))
        await agent.chat("c", "x", mode="code")
        self.assertEqual(model.requests[0][1].tools, [])
        self.assertNotIn("not loaded yet", system(model.requests[0]))


if __name__ == "__main__":
    unittest.main()
