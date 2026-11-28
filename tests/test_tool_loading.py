"""Discover only relevant tools and validate their use on subsequent model steps."""
import unittest

from helpers import calls, discover, make_agent, say, tool


class ToolDiscovery(unittest.IsolatedAsyncioTestCase):
    async def setup_agent(self, *script):
        agent, fake, model = await make_agent(*script)
        self.addAsyncCleanup(agent.close)
        return agent, fake, model

    async def test_each_turn_starts_with_three_searches(self):
        agent, _, model = await self.setup_agent(
            discover("calc"), calls(tool("calc", expression="6*7")), say("42"), say("hi"))
        reply = await agent.chat("c", "what's six times seven")
        await agent.chat("c", "thanks")
        initial = {"search_home", "search_file_tools", "search_assistant"}
        self.assertEqual(set(model.requests[0][1].tools), initial)
        self.assertEqual(set(model.requests[1][1].tools), initial | {"calc"})
        self.assertEqual(set(model.requests[-1][1].tools), initial)
        self.assertIn("42", model.requests[2][0][-1]["content"])
        self.assertEqual(reply.text, "42")

    async def test_direct_and_same_step_calls_are_rejected(self):
        agent, _, model = await self.setup_agent(
            calls(tool("search_assistant", query="calc"), tool("calc", expression="6*7")), say("OK"))
        reply = await agent.chat("c", "what's six times seven")
        denied = next(m for m in model.requests[1][0] if m.get("name") == "calc")
        self.assertIn("unavailable", denied["content"])
        self.assertEqual(reply.tool_calls, 1)

    async def test_home_requires_the_exact_action_to_be_discovered(self):
        agent, fake, model = await self.setup_agent(
            discover("use", action="homeassistant.turn_on"),
            calls(tool("use", action="homeassistant.turn_off", target="Strip Light")),
            say("Couldn't do it."))
        await agent.chat("c", "switch off my strip light")
        self.assertEqual(fake.calls, [])
        self.assertIn("exact Home Assistant action", model.requests[-1][0][-1]["content"])

    async def test_searches_can_be_chained_in_one_turn(self):
        agent, _, model = await self.setup_agent(
            discover("calc"), calls(tool("calc", expression="6*7")),
            discover("write_file"), calls(tool("write_file", path="answer.txt", content="42")),
            say("Saved."))
        await agent.chat("c", "calculate six times seven and save it to a file")
        self.assertIn("Created answer.txt", model.requests[-1][0][-1]["content"])
        self.assertNotIn("read_file", model.requests[-1][1].tools)

    async def test_code_mode_can_discover_files(self):
        agent, fake, model = await self.setup_agent(
            calls(tool("search_home", query="homeassistant.turn_on")), say("No."))
        await agent.chat("c", "x", mode="code")
        self.assertEqual(model.requests[0][1].tools, ["search_file_tools", "search_assistant"])
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
